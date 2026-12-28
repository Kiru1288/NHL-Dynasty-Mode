"""Fan mail: letters that wait for real evidence, and answers that cost something.

A letter is written once a week and never changes under you. A record or a slump is only worth a letter after
enough games. Many answers are promises with a date on them: keep one and the fans trust you, break one and
the same fan writes back.
"""
from __future__ import annotations

import logging
import random
import zlib
from typing import Any, Callable, Dict, List, Optional

from services import bench_buzz_features as bb

log = logging.getLogger(__name__)

KEEP_ANSWERS, KEEP_PROMISES, WEEKLY = 60, 24, 4
MIN_RECORD_GP, MIN_PLAYER_GP, MIN_FARM_GP = 10, 10, 10
TOPIC_REST, PLAYER_REST = 4, 6          # weeks before a topic or a player comes up again
KEPT = {"fan_confidence": 5, "media_pressure": -1}
BROKEN = {"fan_confidence": -6, "media_pressure": 4}

_LABELS = {"fan_confidence": "Fans", "media_pressure": "Media pressure", "player_morale": "His morale", "team_morale": "Team morale", "money": "Cost"}


def store(session: Any) -> Dict[str, Any]:
    st = bb._mailbag_store(session)
    for key, empty in (("promises", []), ("topics", {}), ("people", {}), ("returns", [])):
        if not isinstance(st.get(key), type(empty)):
            st[key] = empty
    return st


def _cursor(session: Any) -> int:
    return int(getattr(session, "calendar_cursor", 0) or 0)


def _season(session: Any) -> int:
    return int(getattr(session, "season_calendar_year", 0) or 0)


def _absolute_week(session: Any) -> int:
    return _season(session) * 53 + _cursor(session) // 7


def preview(effects: Dict[str, float], promise: Optional[Dict[str, Any]] = None) -> str:
    parts = []
    for k, label in _LABELS.items():
        v = effects.get(k)
        if v:
            parts.append(f"{label} ${abs(v):.1f}M" if k == "money" else f"{label} {'+' if v > 0 else ''}{v:g}")
    if promise:
        parts.append(f"keep it: Fans +{KEPT['fan_confidence']}, break it: Fans {BROKEN['fan_confidence']}")
    return ", ".join(parts) or "No change"


def reply(rid: str, label: str, text: str, *, promise: Optional[Dict[str, Any]] = None, **effects: float) -> Dict[str, Any]:
    eff = {k: v for k, v in effects.items() if v}
    return {"id": rid, "label": label, "text": text, "effects": eff, "promise": promise, "effect_preview": preview(eff, promise)}


def promise(kind: str, text: str, days: int, **data: Any) -> Dict[str, Any]:
    return {"kind": kind, "text": text, "days": days, **data}


# ----------------------------------------------------------------- what is true about the club
class Facts:
    def __init__(self, session: Any) -> None:
        self.s = session
        self.tid = str(getattr(session, "user_team_id", "") or "")
        self.team = bb._team(session, self.tid)
        self.nick = bb._nickname(session, self.tid)
        self.games = bb._regular_games(session)
        self.mine = [g for g in self.games if self.tid in (str(g.get("home")), str(g.get("away")))]
        recs = bb._team_records(session, self.games)
        self.rec = recs.get(self.tid) or {}
        self.gp = int(self.rec.get("gp") or 0)
        self.sched = int(getattr(session, "games_per_team_schedule", 82) or 82)
        self.rank = 1 + sum(1 for t, r in recs.items() if t != self.tid and (r.get("pts_pct") or 0) > (self.rec.get("pts_pct") or 0))
        self.clubs = max(1, len(recs))
        self.stats = {str(k): v for k, v in (getattr(session, "player_season_stats", None) or {}).items()
                      if str(v.get("team_id") or "") == self.tid}
        self.roster = [p for p in list(getattr(self.team, "roster", None) or []) if not getattr(p, "retired", False)]

    def results(self, n: int) -> List[bool]:
        return [bb._winner_loser(g)[0] == self.tid for g in self.mine[-n:]]

    def home(self) -> List[bool]:
        return [bb._winner_loser(g)[0] == self.tid for g in self.mine if str(g.get("home")) == self.tid]

    def name(self, p: Any) -> str:
        return bb._fs()._name_str(p)

    def pid(self, p: Any) -> str:
        return str(getattr(p, "id", "") or "")

    def line(self, pid: str) -> Dict[str, int]:
        st = self.stats.get(pid) or {}
        g, a = int(st.get("g") or 0), int(st.get("a") or 0)
        return {"gp": int(st.get("gp") or 0), "g": g, "a": a, "pts": int(st.get("pts") or (g + a)), "pim": int(st.get("pim") or 0)}


def _age(p: Any) -> int:
    try:
        return int(getattr(getattr(p, "identity", None), "age", 0) or getattr(p, "age", 0) or 0)
    except (TypeError, ValueError):
        return 0


def _aav(p: Any) -> float:
    c = getattr(p, "contract", None)
    try:
        return float((c or {}).get("aav_m") or getattr(p, "aav_m", 0) or 0) if isinstance(c, dict) else float(getattr(p, "aav_m", 0) or 0)
    except (TypeError, ValueError):
        return 0.0


def _last(name: str) -> str:
    return str(name or "").split(" ")[-1]


def _one(rng: random.Random, *rows: str) -> str:
    return rng.choice(rows)


Letter = Dict[str, Any]


def _letter(topic: str, subject: str, body: str, facts: List[str], replies: List[Dict[str, Any]], pid: str = "", name: str = "", heat: int = 1) -> Letter:
    return {"topic": topic, "subject": subject, "body": body, "facts": [f for f in facts if f], "replies": replies, "player_id": pid, "player_name": name, "heat": heat}


# ----------------------------------------------------------------- letters about results
def _record(f: Facts, rng: random.Random) -> Optional[Letter]:
    if f.gp < MIN_RECORD_GP:
        return None
    rec, pts, streak, kind = f.rec["record"], int(f.rec["pts"]), int(f.rec.get("streak") or 0), f.rec.get("streak_kind")
    pace = int(round(pts / f.gp * f.sched))
    exp = float(getattr(f.team, "expected_points", 0) or 0)
    left = f.sched - f.gp
    facts = [f"{rec}, {pts} points", f"On pace for {pace} points", f"Rank {f.rank} of {f.clubs} by points percentage", f"Last ten: {f.rec.get('last10')}"]
    win = promise("wins", "Win at least 6 of the next 10 games", 0, need=6, games=10)
    if kind == "L" and streak >= 4:
        n = bb._nw(streak)
        return _letter("record", _one(rng, f"{n.capitalize()} losses in a row", "I sold my Tuesday tickets", "My kid asked if we ever win"),
                       _one(rng, f"{n.capitalize()} straight losses. We are {rec} and I watched all of them. I don't want a speech, I want to know what you are going to do about it.",
                            f"I've had seats in section 112 for eleven years. {n.capitalize()} losses in a row and nobody upstairs has said a word. Say something."), facts,
                       [reply("turn", "Promise a turnaround", "We will win at least six of our next ten. Hold me to it.", promise=win, fan_confidence=2) if left >= 10 else
                        reply("turn", "Say it stops here", "It stops this week. The players have heard it from me.", fan_confidence=1, media_pressure=1),
                        reply("own", "Take the blame", "This is on me, not on the players. I built this roster.", fan_confidence=3, team_morale=1, media_pressure=3),
                        reply("room", "Call out the room", "Some of our players need to look in the mirror.", fan_confidence=4, team_morale=-4)], heat=5)
    if kind == "W" and streak >= 4:
        n = bb._nw(streak)
        return _letter("record", _one(rng, f"{n.capitalize()} in a row!", "I am not shaving until we lose", "Is this what happy feels like?"),
                       _one(rng, f"{n.capitalize()} straight wins and we're {rec}. I haven't washed my jersey since it started. Please tell me you're not going to break this team up.",
                            f"{n.capitalize()} in a row. My neighbour says it's luck. I say it's a team. Who's right?"), facts,
                       [reply("team", "Credit the players", "It's a team. They earned every one of those.", fan_confidence=1, team_morale=2),
                        reply("more", "Promise it keeps going", "We're not done. Six of the next ten, at least.", promise=win, fan_confidence=2) if left >= 10 else
                        reply("more", "Enjoy it", "Enjoy it. We are.", fan_confidence=2),
                        reply("calm", "Keep them calm", "It's a long season. Good weeks don't hang banners.", media_pressure=-3)], heat=3)
    if exp and pace <= exp - 12:
        return _letter("record", _one(rng, "This isn't what you sold me", f"{pace} points? Really?"),
                       f"Before the season everybody had us near {int(round(exp))} points. We're {rec} and heading for {pace}. Did the experts get it wrong, or did you?", facts,
                       [reply("fix", "Promise a trade", "I'm not waiting for this to fix itself. I will bring in help within six weeks.", promise=promise("trade_in", "Trade for an NHL player within six weeks", 42), fan_confidence=3, media_pressure=2),
                        reply("me", "Say you got it wrong", "I did. I thought this group was further along.", fan_confidence=2, team_morale=-2),
                        reply("wait", "Ask for time", "There's enough here to climb back. I'm not going to sell the future for a month of wins.", fan_confidence=-2, media_pressure=-2)], heat=4)
    if exp and pace >= exp + 12:
        return _letter("record", _one(rng, "Go for it", "Nobody saw this coming"),
                       f"{rec} and on pace for {pace}. The previews had us at {int(round(exp))}. Seasons like this don't come around often. Are you going to add to this team or just enjoy the view?", facts,
                       [reply("add", "Promise to add", "I'm going to add. Give me six weeks.", promise=promise("trade_in", "Trade for an NHL player within six weeks", 42), fan_confidence=3, media_pressure=1),
                        reply("trust", "Trust this group", "They got us here. They deserve the chance to finish it.", fan_confidence=-1, team_morale=3),
                        reply("quiet", "Say nothing useful", "We're always looking at ways to get better.", media_pressure=-1)], heat=4)
    return None


def _home(f: Facts, rng: random.Random) -> Optional[Letter]:
    h = f.home()
    if len(h) < 8:
        return None
    w = sum(h)
    if w / len(h) > 0.375:
        return None
    return _letter("home", "I only see us lose", f"I can afford one game a month and I have picked wrong every time. We have won {w} of {len(h)} at home. Is the building cursed?",
                   [f"{w} wins in {len(h)} home games"],
                   [reply("ticket", "Send tickets", "Come back on me. Bring somebody.", fan_confidence=3, money=-0.1),
                    reply("cheap", "Cut prices for a month", "Until we win in our own building, you'll pay less to watch us in it.", fan_confidence=6, money=-1.0),
                    reply("joke", "Blame the building", "We've had someone in to look at it. He said to score more.", fan_confidence=1, media_pressure=1)], heat=3)


def _blowout(f: Facts, rng: random.Random) -> Optional[Letter]:
    for g in reversed(f.mine[-4:]):
        home = str(g.get("home")) == f.tid
        us, them = (g.get("hg"), g.get("ag")) if home else (g.get("ag"), g.get("hg"))
        us, them = int(us or 0), int(them or 0)
        if them - us >= 5:
            opp = bb._nickname(f.s, str(g.get("away") if home else g.get("home")))
            return _letter("blowout", f"{them}-{us}", f"{them}-{us} against the {opp}. {'I was there. I paid for parking.' if home else 'I stayed up for that.'} What did you say to them after?",
                           [f"Lost {them}-{us} to the {opp}", bb._pretty_date(str(g.get("iso") or ""))],
                           [reply("angry", "Say you were furious", "Things I can't print in a letter.", fan_confidence=3, team_morale=-2),
                            reply("refund", "Pay for the parking", "Send me the receipt. That one's on us.", fan_confidence=4, money=-0.2),
                            reply("flush", "Move on", "Nothing. Everybody in that room already knew.", team_morale=2)], heat=4)
    return None


# ----------------------------------------------------------------- letters about players
def _slump(f: Facts, rng: random.Random) -> Optional[Letter]:
    x = bb._slumping_star(f.s, f.tid, f.games)
    if not x or int(x["season_gp"]) < MIN_PLAYER_GP:
        return None
    ln = _last(x["name"])
    dry = f"hasn't scored in {x['drought']} games" if x["drought"] >= 5 else f"has {x['last_pts'] or 'no'} point{'s' if x['last_pts'] != 1 else ''} in his last {x['last_n']}"
    return _letter("slump", _one(rng, f"What's wrong with {ln}?", f"Is {ln} hurt?", f"{ln} is on my jersey"),
                   _one(rng, f"{x['name']} {dry}. I'm not booing him. My section is. What do I tell them?",
                        f"I bought my daughter a {ln} jersey for her birthday and he {dry} since. Fix him, please."),
                   [f"{x['last_pts']} point{'s' if x['last_pts'] != 1 else ''} in his last {x['last_n']}", f"{x['season_pts']} points in {x['season_gp']} games", f"${x['aav']:.1f}M a season" if x["aav"] else ""],
                   [reply("back", f"Stand by {ln}", f"{ln} has carried us before. He'll do it again, and he'll do it here.", player_morale=6, fan_confidence=-1),
                    reply("push", f"Call {ln} out", f"{ln} knows what he's paid to do. So far he hasn't done it.", player_morale=-7, fan_confidence=4, media_pressure=2),
                    reply("keep", "Promise you won't trade him", f"He's not going anywhere. {ln} will be here in two months.", promise=promise("keep", f"Keep {x['name']} for the next 60 days", 60, player_id=x["player_id"]), player_morale=8)],
                   x["player_id"], x["name"], heat=4)


def _star(f: Facts, rng: random.Random) -> Optional[Letter]:
    best = max(((f.line(f.pid(p)), p) for p in f.roster), key=lambda t: t[0]["pts"], default=None)
    if not best or best[0]["gp"] < MIN_PLAYER_GP or best[0]["pts"] < best[0]["gp"]:
        return None
    ln, p = best
    nm = f.name(p)
    c = getattr(p, "contract", None) or {}
    left = (int(c.get("expiry_year") or 0) - _season(f.s)) if isinstance(c, dict) else 9
    rows = [reply("love", "Rave about him", "I've got the best seat in the building and I still can't believe some of it.", player_morale=4, media_pressure=1),
            reply("team", "Spread the credit", f"{_last(nm)} would tell you himself that it starts with his linemates.", team_morale=2),
            reply("keep", "Promise he's staying", f"{_last(nm)} is part of this club. He isn't for sale.", promise=promise("keep", f"Keep {nm} for the next 60 days", 60, player_id=f.pid(p)), fan_confidence=2, player_morale=3)]
    return _letter("star", _one(rng, f"{_last(nm)} for MVP", f"I named the dog {_last(nm)}"),
                   f"{ln['pts']} points in {ln['gp']} games! " + (f"And his contract is nearly up. If {_last(nm)} walks away for nothing I'm walking too." if left <= 1 else _one(rng, "I haven't cheered for anyone like this since I was ten.", "My dad saw the old greats and he says this one belongs with them.")),
                   [f"{ln['g']} goals, {ln['a']} assists", "Contract nearly up" if left <= 1 else ""], rows, f.pid(p), nm, heat=2)


def _goalie(f: Facts, rng: random.Random) -> Optional[Letter]:
    g, lg = bb._user_goalie(f.s, f.tid), bb._league_sv(f.s)
    if not g or g["gp"] < MIN_PLAYER_GP or g["sv"] is None or lg is None:
        return None
    diff, ln = g["sv"] - lg, _last(g["name"])
    facts = [f"{g['name']}: {bb._sv_str(g['sv'])} in {g['gp']} games", f"League average: {bb._sv_str(lg)}"]
    if diff <= -0.010:
        return _letter("goalie", _one(rng, "Try the other goalie", f"I flinch every time they shoot"),
                       f"{g['name']} is at {bb._sv_str(g['sv'])}. I could live with it if I knew somebody was thinking about it. Is somebody thinking about it?", facts,
                       [reply("back", f"Stand by {ln}", f"{ln} is our goalie. We owe him better chances against than he's getting.", player_morale=6, fan_confidence=-2),
                        reply("open", "Open the job up", "The net belongs to whoever stops the puck.", player_morale=-6, fan_confidence=4),
                        reply("buy", "Promise help in net", "We'll bring in a goalie within six weeks.", promise=promise("trade_in", "Bring in a goalie within six weeks", 42, position="G"), fan_confidence=4, player_morale=-4)],
                       g["player_id"], g["name"], heat=4)
    if diff >= 0.012:
        return _letter("goalie", f"Statue of {ln}, please", f"{bb._sv_str(g['sv'])}! I have never felt this safe with a one-goal lead. Don't you dare play him every night until he falls apart.", facts,
                       [reply("rest", "Promise him rest", "He'll get his nights off. We want him fresh in April.", fan_confidence=1, player_morale=2),
                        reply("love", "Agree about the statue", "We've measured the front steps. It fits.", player_morale=4, fan_confidence=1),
                        reply("team", "Credit the defence", "He'd be the first to thank the five guys in front of him.", team_morale=2)], g["player_id"], g["name"], heat=2)
    return None


def _prospect(f: Facts, rng: random.Random) -> Optional[Letter]:
    x = bb._hot_prospect(f.s, f.tid)
    if not x or x["gp"] < MIN_FARM_GP:
        return None
    ln = _last(x["name"])
    return _letter("prospect", _one(rng, f"Free {ln}", f"I drove four hours to see {ln}"),
                   f"{x['pts']} points in {x['gp']} games for {x['affiliate']}. He's {x['age']}. What more does he have to do, fix the ice machine?",
                   [f"{x['g']} goals, {x['a']} assists", f"Age {x['age']}"],
                   [reply("up", "Promise a call-up", f"You'll see {ln} in our jersey within four weeks.", promise=promise("callup", f"Bring up {x['name']} within four weeks", 28, player_id=x["player_id"]), fan_confidence=3),
                    reply("wait", "Say he isn't ready", f"{ln} plays 20 minutes a night there. Up here he'd watch from the bench.", fan_confidence=-2),
                    reply("joke", "Hire him for the ice machine", "Don't give him ideas. He'd be good at that too.", fan_confidence=1)], x["player_id"], x["name"], heat=3)


def _kid(f: Facts, rng: random.Random) -> Optional[Letter]:
    kids = [p for p in f.roster if 0 < _age(p) <= 21 and f.line(f.pid(p))["gp"] >= 5]
    if not kids:
        return None
    p = rng.choice(kids)
    nm, ln = f.name(p), f.line(f.pid(p))
    return _letter("kid", f"Let {_last(nm)} play", f"He's {_age(p)}! I have boots older than him. {ln['pts']} point{'s' if ln['pts'] != 1 else ''} in {ln['gp']} games and he looks like he's having the time of his life. Please don't send him down.",
                   [f"Age {_age(p)}", f"{ln['g']} goals, {ln['a']} assists"],
                   [reply("stay", "Promise he stays up", f"{_last(nm)} stays with the big club.", promise=promise("nhl", f"Keep {nm} on the NHL roster for 30 days", 30, player_id=f.pid(p)), player_morale=6, fan_confidence=1),
                    reply("earn", "Make him earn it", "He stays as long as he's one of our best options. That's the only rule.", player_morale=-1, team_morale=1),
                    reply("boots", "Ask about the boots", "What size? He could use a pair.", player_morale=1, fan_confidence=1)], f.pid(p), nm, heat=2)


def _contract(f: Facts, rng: random.Random) -> Optional[Letter]:
    rows = [p for p in f.roster if _aav(p) >= 6 and f.line(f.pid(p))["gp"] >= 15 and str(bb._fs()._pos_str(p)) != "G"]
    rows = [p for p in rows if f.line(f.pid(p))["pts"] / f.line(f.pid(p))["gp"] < 0.06 * _aav(p)]
    if not rows:
        return None
    p = max(rows, key=_aav)
    nm, ln = f.name(p), f.line(f.pid(p))
    each = _aav(p) * ln["gp"] / f.sched / max(1, ln["pts"])
    return _letter("contract", f"I did the math on {_last(nm)}", f"${_aav(p):.1f} million a year. {ln['pts']} points. That's about ${each:.1f} million a point so far. My raise this year was two percent.",
                   [f"${_aav(p):.2f}M a season", f"{ln['pts']} points in {ln['gp']} games"],
                   [reply("defend", "Defend the contract", "He does a lot that your calculator can't see.", player_morale=4, fan_confidence=-2),
                    reply("agree", "Agree with the math", "I've done the same math. So has he.", player_morale=-6, fan_confidence=3, media_pressure=1),
                    reply("raise", "Offer them a job", "We could use someone who's good with numbers.", fan_confidence=1)], f.pid(p), nm, heat=3)


def _tough(f: Facts, rng: random.Random) -> Optional[Letter]:
    fights = [x for g in f.mine for x in (g.get("fights") or [])]
    if f.gp < 20 or len(fights) > max(1, f.gp // 25):
        return None
    return _letter("tough", "Does anyone here drop the gloves?", f"{f.gp} games and {len(fights) or 'not one'} fight{'s' if len(fights) != 1 else ''}. Other teams take runs at our best players and we skate away. My grandmother is tougher than this.",
                   [f"{len(fights)} fight{'s' if len(fights) != 1 else ''} in {f.gp} games"],
                   [reply("agree", "Say you'll get tougher", "Your grandmother has a point. The message has been passed on.", fan_confidence=3, team_morale=-1),
                    reply("skill", "Defend the way you play", "The best answer to a cheap hit is a power-play goal.", team_morale=2, fan_confidence=-1),
                    reply("sign", "Ask about the grandmother", "Is she a free agent?", fan_confidence=2)], heat=2)


# ----------------------------------------------------------------- letters about the club
def _rumour(f: Facts, rng: random.Random) -> Optional[Letter]:
    ev = bb._user_trade_rumour(f.s, f.tid)
    if not ev:
        return None
    age = bb._days_between(str(ev.get("calendar_iso") or ""), bb._today_iso(f.s))
    nm = str(ev.get("player_name") or "")
    pid = str(ev.get("player_id") or "")
    if age is None or age > 14 or not nm:
        return None
    if pid not in {f.pid(p) for p in f.roster}:
        return _letter("rumour", f"Are we getting {_last(nm)}?", f"My phone says we're in on {nm}. My phone has been wrong before. Is it wrong now?", [str(ev.get("headline") or "")],
                       [reply("yes", "Admit you like him", "I'd be bad at my job if I didn't like him.", fan_confidence=2, media_pressure=3),
                        reply("no", "Shut it down", "Your phone is wrong.", fan_confidence=-1, media_pressure=-3),
                        reply("phone", "Get a new phone", "Try turning it off and on again. That's what I do with mine.", fan_confidence=1)], pid, nm, heat=3)
    return _letter("rumour", f"Don't you dare trade {_last(nm)}", f"I read we're shopping {nm}. If he goes, my jersey is going on your lawn.", [str(ev.get("headline") or "")],
                   [reply("keep", "Promise he stays", "Keep your jersey. He's staying.", promise=promise("keep", f"Keep {nm} for the next 60 days", 60, player_id=pid), fan_confidence=3, player_morale=6),
                    reply("listen", "Be honest about it", "Teams call. I pick up. That's the job.", player_morale=-4, media_pressure=1, fan_confidence=1),
                    reply("lawn", "Mention the lawn", "I rent.", fan_confidence=1)], pid, nm, heat=4)


def _cap(f: Facts, rng: random.Random) -> Optional[Letter]:
    try:
        space = float(getattr(f.team, "cap_space_m", None))
    except (TypeError, ValueError):
        return None
    if space < 6 or f.gp < MIN_RECORD_GP:
        return None
    return _letter("cap", f"${space:.0f} million is just sitting there", f"I looked it up. We have ${space:.1f} million in cap room. I'm not an expert, but I think hockey players cost money and we could use one.", [f"${space:.1f}M in cap space"],
                   [reply("spend", "Promise to spend it", "You're right. We'll put it to work within six weeks.", promise=promise("trade_in", "Trade for an NHL player within six weeks", 42), fan_confidence=3, media_pressure=2),
                    reply("save", "Explain the plan", "Our own players need new contracts soon. That's who it's for.", team_morale=2, fan_confidence=-1),
                    reply("expert", "Admit he's right", "For somebody who isn't an expert, you've summed up my whole job.", fan_confidence=1)], heat=2)


def _opening(f: Facts, rng: random.Random) -> Optional[Letter]:
    if f.gp >= MIN_RECORD_GP or _phase(f.s) not in ("preseason", "regular", "regular_season"):
        return None
    exp = int(round(float(getattr(f.team, "expected_points", 0) or 0)))
    return _letter("opening", _one(rng, "What are we aiming for?", "Do I buy the playoff package?"),
                   (f"The previews say {exp} points. " if exp else "") + _one(rng, "I have to decide about playoff tickets by Friday. What would you do?", "Give it to me straight, before I tell everyone at work this is our year."),
                   [f"Projected for {exp} points" if exp else ""],
                   [reply("playoffs", "Promise the playoffs", "Buy them. We're going to the playoffs.", promise=promise("playoffs", "Make the playoffs this season", 0), fan_confidence=5, media_pressure=3),
                    reply("grow", "Talk about growing", "Buy a rink-side seat instead. You'll want to say you saw these kids first.", fan_confidence=1, media_pressure=-2),
                    reply("work", "Protect them at work", "I'd wait before telling the people at work.", fan_confidence=-2, media_pressure=-3)], heat=3)


def _phase(session: Any) -> str:
    return str(getattr(session, "phase", "") or "").lower()


def _captain(f: Facts, rng: random.Random) -> Optional[Letter]:
    from services.legacy_hall import current_captains

    if f.gp < 5 or current_captains(f.s, f.tid)["captain"]:
        return None
    return _letter("captain", "Who is our captain?", "My son is doing a school project on our captain. I told him to pick another topic because we don't seem to have one. He's nine. He cried.", ["No captain named"],
                   [reply("name", "Promise a captain", "Tell him to wait a week. He'll have a name.", promise=promise("captain", "Name a captain within 14 days", 14), fan_confidence=2),
                    reply("group", "Say everyone leads", "Tell him we have twenty-three of them.", fan_confidence=-1, team_morale=1),
                    reply("tour", "Invite the boy", "Bring him to practice. He can write about all of them.", fan_confidence=3, money=-0.1)], heat=3)


_EVERYDAY = [
    ("goalsong", "The goal song", "I love this team. I hate the goal song. It sounds like a fax machine at a wedding. Can we vote on a new one?",
     [("vote", "Hold a vote", "Voting opens Monday. Please don't let it be a joke entry.", dict(fan_confidence=3)), ("keep", "Keep the song", "The players like it. I like it. I'm sorry.", dict(team_morale=1, fan_confidence=-1)), ("fax", "Defend fax machines", "We still close trades on one of those.", dict(fan_confidence=1))]),
    ("prices", "Eighteen dollars for a beer", "Eighteen dollars. For one beer. I could buy a stick for that. A small one.",
     [("cut", "Cut the prices", "You're right. Family prices start next home game.", dict(fan_confidence=6, money=-1.2)), ("half", "Do one cheap night a month", "First Tuesday of the month, everything's half price.", dict(fan_confidence=3, money=-0.4)), ("no", "Explain the bills", "Those beers pay for the third pairing.", dict(fan_confidence=-3))]),
    ("rink", "Our rink is closing", "The outdoor rink where I learned to skate is closing. The boards are rotten and the city has no money. I thought you should know.",
     [("pay", "Pay for new boards", "Not on our watch. The boards are ordered.", dict(fan_confidence=6, team_morale=1, money=-0.8)), ("skate", "Send the players to help", "Some of our guys will be there Saturday with hammers.", dict(fan_confidence=3, team_morale=2)), ("sorry", "Say you're sorry", "I'm sorry to hear it. Every one of us started on a rink like that.", dict(fan_confidence=-1))]),
    ("seat", "My dad's seat", "My dad had the same seat for 40 years. He died this summer. I'm coming to a game for the first time without him and I'd like to sit there.",
     [("seat", "Give them the seat", "It's yours that night, and so is the one beside it.", dict(fan_confidence=3, money=-0.1)), ("name", "Put his name on it", "The seat is yours, and it has his name on it now. For good.", dict(fan_confidence=5, team_morale=1, money=-0.2)), ("card", "Send a card", "All of us here are thinking of you.", dict(fan_confidence=1))]),
    ("mascot", "The mascot scared my son", "Your mascot jumped out at my son and now he won't go into the garage. He thinks it's in there.",
     [("sorry", "Send the mascot to apologise", "He'll come by. He'll knock first.", dict(fan_confidence=2, money=-0.1)), ("garage", "Check the garage", "We counted. All mascots are accounted for.", dict(fan_confidence=2)), ("tough", "Say it builds character", "He'll thank us when he's a goalie.", dict(fan_confidence=-1, media_pressure=1))]),
    ("tryout", "Tryout request", "I'm 46, I play Thursday nights, and I had two goals last week. One was off my face but it counted. When are tryouts?",
     [("invite", "Invite him to a practice", "Tuesday, ten o'clock. Bring your face.", dict(fan_confidence=3, team_morale=2)), ("scout", "Send a scout", "A scout will be there Thursday. Try not to look for him.", dict(fan_confidence=2)), ("no", "Turn him down gently", "Our contract offers start at two goals off the face.", dict(fan_confidence=1))]),
    ("bus", "We drove nine hours", "Six of us drive nine hours every February to see one game. It's not a complaint. I just wanted somebody to know.",
     [("meet", "Meet them at the door", "Somebody knows now. I'll be at the door.", dict(fan_confidence=4)), ("bench", "Let them watch warm-up from the bench", "Come early. We'll make room on the bench.", dict(fan_confidence=3, team_morale=1)), ("gas", "Pay for the gas", "Keep the receipts.", dict(fan_confidence=3, money=-0.1))]),
    ("jersey", "Bring back the old jerseys", "Whoever designed the new ones should have to wear them to a wedding. Bring back the ones from when I was a kid.",
     [("night", "Do a throwback night", "One night, the old ones, the whole team.", dict(fan_confidence=4, money=-0.5)), ("like", "Defend the new ones", "I like them. My wife doesn't either.", dict(fan_confidence=-1)), ("wed", "Accept the wedding idea", "I'll pass it on to him. He's getting married in June.", dict(fan_confidence=1))]),
]


def _everyday(topic: str, subject: str, body: str, rows: Any) -> Callable[[Facts, random.Random], Letter]:
    return lambda f, rng: _letter(topic, subject, body, [], [reply(r, label, text, **eff) for r, label, text, eff in rows], heat=1)


WRITERS: List[Callable[[Facts, random.Random], Optional[Letter]]] = [_opening, _record, _blowout, _home, _slump, _star, _goalie, _prospect, _kid, _contract, _tough, _rumour, _cap, _captain]


# ----------------------------------------------------------------- the week's bag
def week_letters(session: Any) -> List[Letter]:
    st = store(session)
    key = f"{_season(session)}w{_cursor(session) // 7}"
    week = st.get("week")
    if isinstance(week, dict) and week.get("key") == key:
        return week["letters"]
    f = Facts(session)
    rng = random.Random(zlib.crc32(f"mail2|{getattr(session, 'session_id', '')}|{key}|{f.tid}".encode()))
    now = _absolute_week(session)
    rested = lambda book, k, gap: now - int(st[book].get(k, -999)) >= gap  # noqa: E731
    found: List[Letter] = []
    for w in WRITERS:
        try:
            x = w(f, rng)
        except Exception:
            log.debug("letter skipped: %s", getattr(w, "__name__", "?"), exc_info=True)
            continue
        if x and rested("topics", x["topic"], 40 if x["topic"] == "opening" else TOPIC_REST) and (not x["player_id"] or rested("people", x["player_id"], PLAYER_REST)):
            found.append(x)
    found.sort(key=lambda x: (-x["heat"], rng.random()))
    letters, seen = [], set()
    for x in found:
        if len(letters) >= WEEKLY - 1:
            break
        if x["player_id"] and x["player_id"] in seen:
            continue
        seen.add(x["player_id"])
        letters.append(x)
    everyday = [e for e in _EVERYDAY if rested("topics", e[0], 40)]
    if everyday:
        letters.append(_everyday(*rng.choice(everyday))(f, rng))
    try:
        canadian = bool(bb._fs()._is_canadian_franchise_team(f.team))
    except Exception:
        canadian = False
    used: set = set()
    for x in letters:
        x.update(bb._fan_voice(rng, canadian, used), id=f"{key}:{x['topic']}")
        st["topics"][x["topic"]] = now
        if x["player_id"]:
            st["people"][x["player_id"]] = now
    # The fan you made a promise to writes back first.
    back, st["returns"] = list(st["returns"]), []
    for i, r in enumerate(back[:2]):
        letters.insert(0, {**r, "id": f"{key}:back{i}"})
    st["week"] = {"key": key, "letters": letters[:WEEKLY + 1]}
    return st["week"]["letters"]


def mailbag(session: Any) -> Dict[str, Any]:
    st = store(session)
    answered = st["answered"]
    letters = [dict(x, answered=dict(answered[x["id"]]) if isinstance(answered.get(x["id"]), dict) else None) for x in week_letters(session)]
    bb._attach_faces(session, [x for x in letters if x.get("player_id")])
    prof = bb._fs()._get_team_fan_profile(session, str(session.user_team_id)) or {}
    key = st["week"]["key"]
    history = sorted((dict(v) for v in answered.values() if isinstance(v, dict) and v.get("week_key") != key), key=lambda r: -int(r.get("n") or 0))
    num = lambda k: round(float(prof[k]), 1) if prof.get(k) is not None else None  # noqa: E731
    today = bb._today_iso(session)
    return {
        "week_key": key, "week_label": f"Week of {bb._pretty_date(today)}" if today else "This week", "team_name": bb._team_name(session, str(session.user_team_id)),
        "letters": letters, "answered_count": sum(1 for x in letters if x["answered"]),
        "fan_confidence": num("fan_confidence"), "fan_confidence_last_week": num("fan_confidence_last_week"), "fan_trust_in_gm": num("fan_trust_in_gm"),
        "promises": [dict(p, left=_left(session, p), progress=_progress(session, p)) for p in reversed(st["promises"])][:8], "history": history[:8],
    }


# ----------------------------------------------------------------- answering
def _trust(session: Any, d: float) -> None:
    prof = bb._fs()._get_team_fan_profile(session, str(session.user_team_id))
    prof["fan_trust_in_gm"] = round(max(0.0, min(100.0, float(prof.get("fan_trust_in_gm") or 50) + d)), 2)


def _apply(session: Any, effects: Dict[str, float], pid: str = "", label: str = "Fan mail") -> None:
    from services import drama_events as de

    eff = {k: v for k, v in effects.items() if k != "money"}
    if eff:
        de._psych(session, str(session.user_team_id), pid, eff)
    if effects.get("money"):
        de._market_rev(session, bb._team(session, str(session.user_team_id)), float(effects["money"]), label, tag="Fan Mail")


def answer(session: Any, letter_id: str, reply_id: str) -> Dict[str, Any]:
    """Send one reply. Each letter is answered once."""
    st = store(session)
    if letter_id in st["answered"]:
        raise ValueError("You already answered that letter.")
    x = next((x for x in week_letters(session) if x["id"] == letter_id), None)
    if x is None:
        raise ValueError("That letter is no longer in this week's mail.")
    r = next((r for r in x["replies"] if r["id"] == reply_id), None)
    if r is None:
        raise ValueError("Unknown reply.")
    prof = lambda: float(bb._fs()._get_team_fan_profile(session, str(session.user_team_id)).get("fan_confidence", 0) or 0)  # noqa: E731
    before = prof()
    _apply(session, r["effects"], x.get("player_id") or "", f"Fan mail: {x['subject']}")
    if r.get("promise"):
        _make(session, x, r)
    row = {"letter_id": letter_id, "week_key": st["week"]["key"], "reply_id": reply_id, "label": r["label"], "text": r["text"], "subject": x["subject"], "author": x["author"], "town": x["town"],
           "day": _cursor(session), "n": 1 + max([int((v or {}).get("n") or 0) for v in st["answered"].values()] or [0]), "iso": bb._today_iso(session), "effect_preview": r["effect_preview"],
           "promise": (r.get("promise") or {}).get("text"), "fan_confidence_before": round(before, 1), "fan_confidence_after": round(prof(), 1)}
    st["answered"][letter_id] = row
    for k in sorted(st["answered"], key=lambda k: int((st["answered"][k] or {}).get("n") or 0))[:max(0, len(st["answered"]) - KEEP_ANSWERS)]:
        st["answered"].pop(k)
    session._bench_buzz_cache = None
    return row


def _make(session: Any, x: Letter, r: Dict[str, Any]) -> None:
    f, p = Facts(session), dict(r["promise"])
    p.update(id=x["id"], status="open", author=x["author"], town=x["town"], season=_season(session), day=_cursor(session), gp=f.gp, wins=int(f.rec.get("w") or 0),
             roster=[f.pid(q) for q in f.roster], player_name=x.get("player_name"), subject=x["subject"])
    st = store(session)
    # The same promise twice is one promise.
    if any(q["status"] == "open" and q["kind"] == p["kind"] and q.get("player_id") == p.get("player_id") for q in st["promises"]):
        return
    st["promises"] = (st["promises"] + [p])[-KEEP_PROMISES:]


# ----------------------------------------------------------------- keeping score
def _left(session: Any, p: Dict[str, Any]) -> Optional[int]:
    return max(0, int(p["days"]) - (_cursor(session) - int(p["day"]))) if p["status"] == "open" and p.get("days") and p["season"] == _season(session) else None


def _progress(session: Any, p: Dict[str, Any]) -> str:
    if p["status"] != "open" or p["kind"] != "wins":
        return ""
    f = Facts(session)
    return f"{int(f.rec.get('w') or 0) - p['wins']} wins in {f.gp - p['gp']} games"


def _verdict(session: Any, p: Dict[str, Any], f: Facts) -> Optional[bool]:
    """True kept, False broken, None too early."""
    kind, now = p["kind"], {f.pid(q) for q in f.roster}
    over = p["season"] != _season(session) or (bool(p["days"]) and _cursor(session) - int(p["day"]) >= int(p["days"]))
    if kind == "wins":
        won, played = int(f.rec.get("w") or 0) - p["wins"], f.gp - p["gp"]
        if p["season"] != _season(session):
            return False
        return True if won >= p["need"] else (False if played - won > p["games"] - p["need"] else None)
    if kind == "keep":
        owner = bb._roster_index(session).get(str(p["player_id"]))
        gone = owner is not None and owner[0] != f.tid
        return False if gone else (True if over else None)
    if kind == "nhl":
        return False if str(p["player_id"]) not in now and not _injured(session, f, p["player_id"]) else (True if over else None)
    if kind == "callup":
        return True if str(p["player_id"]) in now else (False if over else None)
    if kind == "trade_in":
        want = str(p.get("position") or "")
        got = [q for q in f.roster if f.pid(q) not in p["roster"] and _from_outside(session, f, q, p) and (not want or bb._fs()._pos_str(q) == want)]
        return True if got else (False if over else None)
    if kind == "captain":
        from services.legacy_hall import current_captains

        return True if current_captains(session, f.tid)["captain"] else (False if over else None)
    if kind == "playoffs":
        if p["season"] == _season(session) and _phase(session) in ("preseason", "regular", "regular_season", "playoff_ready"):
            return None
        return _made_playoffs(session, f.tid, p["season"])
    return None


def _injured(session: Any, f: Facts, pid: Any) -> bool:
    return any(f.pid(q) == str(pid) for q in list(getattr(f.team, "injured_reserve", None) or []))


def _from_outside(session: Any, f: Facts, q: Any, p: Dict[str, Any]) -> bool:
    """Came from another club after the promise, not up from the farm."""
    for t in list(getattr(getattr(getattr(session, "sim", None), "league", None), "trade_history", None) or [])[-60:]:
        if not isinstance(t, dict) or int(t.get("season_year") or p["season"]) != p["season"]:
            continue
        for m in t.get("moved_players") or []:
            if str(m.get("asset_id") or "") == f.pid(q) and str(m.get("acquiring_team_id") or "") == f.tid:
                return True
    return False


def _made_playoffs(session: Any, tid: str, season: int) -> Optional[bool]:
    for src in (getattr(session, "playoff_live", None), getattr(session, "playoff_payload", None)):
        if not isinstance(src, dict) or int(src.get("season_year") or season) != season:
            continue
        ids = _team_ids(src)
        if ids:
            return tid in ids
    return None


def _team_ids(node: Any, depth: int = 0) -> set:
    out: set = set()
    if depth > 5:
        return out
    if isinstance(node, dict):
        for k, v in node.items():
            if k in ("home_id", "away_id", "team_high_id", "team_low_id") and v not in (None, ""):
                out.add(str(v))
            elif isinstance(v, (dict, list)):
                out |= _team_ids(v, depth + 1)
    elif isinstance(node, list):
        for v in node[:64]:
            out |= _team_ids(v, depth + 1)
    return out


def tick(session: Any) -> None:
    """Daily: settle promises. The fan writes back in the next bag."""
    st = getattr(session, "bench_buzz_mailbag", None)
    if not isinstance(st, dict) or not any(p.get("status") == "open" for p in st.get("promises") or []):
        return
    st, f = store(session), Facts(session)
    for p in st["promises"]:
        if p["status"] != "open":
            continue
        kept = _verdict(session, p, f)
        if kept is None:
            continue
        p.update(status="kept" if kept else "broken", settled=bb._today_iso(session))
        p.pop("roster", None)
        eff = KEPT if kept else BROKEN
        _apply(session, eff)
        _trust(session, 4 if kept else -6)
        what = p["text"][0].lower() + p["text"][1:]
        st["returns"].append(_letter(
            "back", "You kept your word" if kept else "You promised", f"You said you would {what}. " + ("You did it. I'd forgotten what that feels like. Thank you." if kept else "I told people you meant it. I feel stupid now."),
            [preview(eff), f"GM trust {'+4' if kept else '-6'}"],
            [reply("thanks", "Thank them", "Thanks for holding me to it.", fan_confidence=1), reply("next", "Aim higher", "Wait until you see what's next.", fan_confidence=2, media_pressure=2)] if kept else
            [reply("sorry", "Apologise", "You're right. I said it and I didn't do it.", fan_confidence=2, media_pressure=1), reply("why", "Explain", "Things changed. I should have told you before you read it.", media_pressure=-1), reply("shrug", "Shrug it off", "That's hockey.", fan_confidence=-3)],
            heat=9) | {"author": p["author"], "town": p["town"]})
        session._bench_buzz_cache = None
