"""Draft night: two people on television, everybody else on their phones.

Every pick is talked about by the booth and by the crowd, from what really happened: how far he fell, how early he went,
what the club needed, what was said about him all winter. Nobody on the feed knows more than the public does.

Mood         your fans judge you on the public list, pick by pick. It ends the night as real fan trust, up or down.
The floor    who picks before you and wants a man on your shortlist. Read off the clubs' real boards; one word in five is wrong.
Green room   the invited men who still have not heard their name.
The call     you phone every man you take. What you tell him, he remembers. A promise is checked in the fall.
Draft card   four questions before the first pick. Every right answer is scouting money for next season.
Front page   the morning after.

State: ``session.draft_state["night"]``; promises live on ``session.draft_promises`` and the prize on ``session.scouting_prize``.
"""
from __future__ import annotations

import logging
import random
import zlib
from typing import Any, Dict, List, Optional

from services.war_room import _club, _last, _teams, _uid

_log = logging.getLogger(__name__)

HOST, EXPERT = "Dana Whitlock", "Gus Marchetti"
PRIZE, ALL = 25_000, 50_000
WRONG = 0.2                  # how often the word on the floor is made up
PROMISE_DAY = 12             # of the new season

WHO = {"fan": ("@row11_{c}", "{club} fan"), "fan2": ("@{c}_since_birth", "{club} fan"), "rival": ("@{r}_forever", "{rival} fan"), "desk": ("@LaineOnHockey", "Reporter"),
       "stats": ("@shotsagainst", "Stats blog"), "home": ("@{town}_rink", "His home rink"), "joke": ("@zambonidriver4", "Drives the ice machine")}

BOOTH = {
    "first": (("The first pick is in. {name} goes to the {club}.", "He has been the name all year. No games, no tricks."), ("With the first pick, the {club} take {name}.", "They had a whole winter to think about it, and they did not blink.")),
    "first_odd": (("The {club} start with {name}, and the room did not expect that.", "Number {rank} on the public list. Somebody in that office is very sure of himself."),),
    "fell": (("{name} finally hears his name. The {club} take him at {no}.", "He was number {rank} on the list. Somebody just got lucky."), ("The wait is over for {name}. He is going to the {club}.", "{fell} clubs could have had him earlier and walked past. I would frame that list."),
             ("The {club} did not even use their time. It's {name}.", "Number {rank} on the list, still here at {no}. I would have run to the stage.")),
    "reach": (("The {club} take {name}. That is a surprise.", "Number {rank} on the public list. They like him a lot more than everyone else does."), ("Listen to this room. {name}, to the {club}.", "You could have had him much later. They were afraid somebody else knew."),
              ("The {club} go their own way with {name}.", "Either they saw something, or they saw the wrong game.")),
    "need": (("The {club} take {name}.", "They were short of a {pos}. Now they are not."), ("{name} is going to the {club}.", "Look at that depth chart. It had to be a {pos}.")),
    "goalie": (("A goalie! {name} goes to the {club}.", "You wait four years for a goalie and lose sleep in all of them."), ("The {club} take a goalie, {name}.", "He will not play for a while. That is the deal with goalies.")),
    "story": (("{name} goes to the {club}.", "We all heard what was said about him this winter. The {club} heard it too, and took him."),),
    "points": (("The {club} call {name}.", "{points} points in {gp} games. Somebody has to put the puck in the net."),),
    "plain": (("The {club} take {name}.", "A {pos} from {team}. About where we had him."), ("{name} is going to the {club}.", "Nobody is shocked and nobody is angry. That is a good pick."), ("The {club} are happy with {name}.", "I saw him play for {team} in the winter. Honest player."),
              ("At {no}, the {club} take {name}.", "Right on the list. The scouts can go to bed."), ("Next up are the {club}, and it's {name}.", "He was next on most lists, so they kept it simple.")),
    "mine_good": (("And it's in. {name} is yours.", "Number {rank} on the list, at {no}. This building should be louder."), ("You take {name}, and you hear the room.", "{fell} spots below where the list had him. That is how good drafts happen."),
                  ("{name} is still here, and you do not let him go.", "I had him gone an hour ago. Number {rank}."), ("Your pick is {name}.", "Somebody at another table just closed his laptop.")),
    "mine_odd": (("You have made your pick. {name}.", "That is early. Number {rank} on the list. I hope your scouts sleep well."), ("You go with {name}.", "Not many people had him here. If you are right, nobody will remember that."),
                 ("It's {name}. Well.", "Number {rank} on the public list. You clearly have a different one.")),
    "mine": (("Your pick is in. It's {name}.", "No drama. He was right there on the list."), ("{name} walks up to your table.", "A {pos} from {team}. That makes sense for this club."), ("You take {name}.", "No fireworks. You got the man you were supposed to get.")),
}
POSTS = {
    "fell": (("fan", "HOW was he still there"), ("fan2", "I have not stopped shouting. My neighbour knocked."), ("rival", "We passed on him. We really passed on him."), ("desk", "Scouts I spoke to had {last} gone long before {no}."), ("fan", "Best pick we have made in years and it was a gift"),
             ("stats", "{last} at {no} is the best value on the board so far."), ("joke", "somebody check on the clubs that skipped him"), ("fan", "I had already given up on him. Then they read his name."), ("fan2", "Do not wake me up"),
             ("fan", "Number {rank}. At {no}. Read it again."), ("rival", "Of course he falls to the {club}"), ("fan2", "Whoever is in charge tonight, thank you"), ("home", "He sat there all that time. Now they get his best.")),
    "reach": (("fan", "who"), ("fan2", "We could have had him in an hour. In a taxi."), ("stats", "Our list had {last} at {rank}. The {club} took him at {no}."), ("rival", "Thank you {club}, very kind"), ("desk", "I'm told the {club} had {last} much higher than the public list."), ("fan", "I will give him a chance. I will also be sad tonight."), ("joke", "never heard of him, already love him"), ("fan2", "I trust them. I do not know why, but I do."), ("fan", "Everyone at my table said the same word"), ("rival", "The {club} had a list from a different sport")),
    "plain": (("fan", "Fine. Good. I am calm."), ("fan2", "Looked him up. I like him."), ("home", "He learned to skate on our ice. We are all crying here."), ("desk", "{last} to the {club}. No surprise in the room."), ("rival", "Boring pick. Which means it is a good one."), ("stats", "{last}: {points} points in {gp} games. Solid."),
              ("joke", "seven years from now I will say I called it"), ("fan", "Welcome {last}! Please be good"), ("home", "Nobody in this town is going to work tomorrow."), ("fan2", "Wanted somebody else, will buy the shirt anyway"), ("fan", "Another {pos}. I can live with that."), ("fan2", "Our kids are getting good, I think"), ("fan", "Nobody yelled in my house, so it is a good pick"),
              ("home", "He still owes our canteen for two hot dogs. Proud of him."), ("desk", "The {club} liked {last} since the fall, I'm told."), ("rival", "He would have looked better with us")),
    "goalie": (("fan", "A GOALIE"), ("fan2", "See him in five years then"), ("joke", "goalies are strange and I respect that"), ("stats", "Goalies picked this early work out about half the time."), ("home", "He used to stop tennis balls behind our school."), ("fan", "You can never have enough goalies. I keep telling myself that."), ("rival", "Bold. Goalies are bold.")),
    "story": (("desk", "The {club} looked into the talk about {last} themselves. They were fine with it."), ("fan", "So we don't care about what everyone said? OK then"), ("rival", "Good luck with that one"), ("home", "We know the real {last}. You got a good one.")),
    "need": (("fan", "FINALLY a {pos}"), ("fan2", "It only took them years to notice we need a {pos}"), ("stats", "The {club} were thin here. This helps in a few years.")),
    "stolen": (("fan", "They took our guy. They took him right in front of us."), ("fan2", "{last} was supposed to be ours"), ("rival", "Was somebody waiting for {last}? Sorry")),
    "round": (("desk", "That is round {round} done. Nobody has slept."), ("joke", "round {round} complete, the coffee machine is not")),
}
CALLS = {"job": ("There is a job for you in October", "He will expect to play for you when the season starts."),
         "time": ("Take your time, we are not in a hurry", "Calm. It works best on a patient man."),
         "one": ("You were first on our list all night", "He loves it, if he believes it.")}


# ------------------------------------------------------------------ small things
def _ds(s: Any) -> Dict[str, Any]:
    d = getattr(s, "draft_state", None)
    return d if isinstance(d, dict) else {}


def night(s: Any) -> Dict[str, Any]:
    d = _ds(s)
    n = d.get("night")
    if not isinstance(n, dict):
        n = {"mood": 50.0, "why": [], "feed": [], "booth": [], "used": {}, "calls": {}, "card": {}, "card_done": None, "room": [], "said": [], "lost": 0, "floor": None, "end": None}
        if d.get("draft_started"):
            d["night"] = n
    return n


def _pick(n: Dict[str, Any], key: str, rows: Any, r: random.Random) -> Any:
    """Not a line you heard a moment ago."""
    used = n["used"].setdefault(key, [])
    fresh = [x for x in rows if x[1] not in used] or [min(rows, key=lambda x: used.index(x[1]))]
    x = r.choice(fresh)
    n["used"][key] = [u for u in used if u != x[1]][-20:] + [x[1]]
    return x


POS = {"C": "centre", "LW": "winger", "RW": "winger", "W": "winger", "D": "defenceman", "G": "goalie"}


def _slug(t: str) -> str:
    return "".join(c for c in str(t).lower() if c.isascii() and c.isalnum()) or "hockey"


def _wants(s: Any, tid: str) -> List[str]:
    m = {"Center Depth": ["C"], "Wing Depth": ["LW", "RW", "W"], "Right-Shot Defense": ["D"], "Goalie Pipeline": ["G"]}
    snap = (_ds(s).get("team_needs_snapshot") or {}).get(tid) or []
    return [p for x in snap for p in m.get(x.get("category"), [])]


def _shortlist(s: Any) -> Dict[str, Dict[str, Any]]:
    from services.franchise_scouting import _ensure_scouting_state

    P = _ensure_scouting_state(s).get("prospects") or {}
    return {str(k): v for k, v in P.items() if isinstance(v, dict) and (v.get("watchlist") or v.get("target")) and not v.get("do_not_draft")}


# ------------------------------------------------------------------ a pick is made
def on_pick(s: Any, res: Dict[str, Any], entry: Dict[str, Any]) -> None:
    """Called once for every pick, right after it is final."""
    d, n = _ds(s), night(s)
    no, rank, tid, pid = int(res["overall_pick"]), int(res.get("final_rank") or res["overall_pick"]), str(res["team_id"]), str(res["prospect_id"])
    rnd, mine, uid = int(res.get("round") or 1), tid == _uid(s), _uid(s)
    r = random.Random(zlib.crc32(f"{getattr(s, 'session_id', '')}|night|{d.get('draft_year')}|{no}|{pid}".encode()))
    wants = _wants(s, tid)
    pos, room = str(res.get("position") or ""), max(5, int(no * (0.3 if rnd == 1 else 0.6)))      # late in the night everybody has fallen
    from services.war_room import state as war

    talk = war(s)["public"].get(pid) if int(d.get("draft_year") or 0) == war(s)["year"] else None
    others = [t for t in _teams(s) if t != tid]
    club = _club(res.get("team_name"))
    rival = _club(getattr(_teams(s).get(r.choice(others)), "name", "")) if others else "Rivals"
    town = str(entry.get("hometown") or entry.get("birth_city") or "his town")
    pts, gp = int(entry.get("points") or 0), int(entry.get("gp") or entry.get("games_played") or 0)
    f = {"name": res["prospect_name"], "last": _last(res["prospect_name"]), "club": club, "no": no, "rank": rank, "pos": POS.get(pos, "player"), "team": str(entry.get("team_name") or "his junior club"),
         "points": pts, "gp": gp, "fell": max(1, no - rank), "round": rnd, "rival": rival, "c": _slug(club), "r": _slug(rival), "town": _slug(town)}
    kind = "fell" if no - rank >= room else "reach" if rank - no >= room else "goalie" if pos == "G" else "story" if talk and talk["by"] < 0 else "need" if pos in wants[:3] and r.random() < 0.5 else "plain"
    say = ("first" if rank <= 2 else "first_odd") if no == 1 else {"fell": "mine_good", "reach": "mine_odd"}.get(kind, "mine") if mine else "points" if kind == "plain" and gp >= 20 and pts >= gp * 1.25 and r.random() < 0.6 else kind
    if rnd <= 2 or mine or kind in ("fell", "reach") and r.random() < 0.35:
        a, b = _pick(n, say, BOOTH[say], r)
        n["booth"] = (n["booth"] + [{"no": no, "tid": tid, "mine": mine, "lines": [{"who": HOST, "text": a.format(**f)}, {"who": EXPERT, "text": b.format(**f)}]}])[-12:]

    said: set = set()

    def post(key: str, about: str = tid, only: Optional[str] = None) -> None:
        rows = [x for x in POSTS[key] if x[0] not in said and (only is None or x[0] == only) and not (x[0] == "stats" and "{points}" in x[1] and gp < 10)]
        if not rows:
            return
        who, text = _pick(n, f"p_{key}", rows, r)
        g = dict(f)
        if about != tid:                      # our own fans, talking about somebody else's pick
            g.update(club=_club(getattr(_teams(s).get(about), "name", "")), rival=club)
            g.update(c=_slug(g["club"]), r=_slug(club))
        said.add(who)                         # nobody posts twice about the same pick
        h, is_ = WHO[who]
        n["feed"].append({"no": no, "tid": about if who in ("fan", "fan2") else tid if who == "rival" and about != tid else "", "who": who, "handle": h.format(**g), "is": is_.format(**g), "text": text.format(**g),
                          "likes": int((40 if rnd > 1 else 300) * r.uniform(0.3, 4) * (3 if kind in ("fell", "reach") else 1)), "mine": mine or about == uid})

    many = 4 if mine else 2 if rnd == 1 else 1 if (rnd == 2 or r.random() < 0.3) else 0
    if no <= 3 and not mine:
        many = 3
    for i in range(many):
        post(kind if i < 2 or kind in ("plain", "fell", "reach") else "plain")
    # ---- your fans
    wish = _shortlist(s)
    if mine:
        by = max(-10.0, min(12.0, (no - rank) / max(4.0, no * 0.3) * 5)) * (1.0 if rnd == 1 else 0.35 if rnd <= 3 else 0.08) + (3 if pos in wants[:3] else 0) * (1.0 if rnd == 1 else 0.4)
        _mood(n, by, f"#{no} {f['last']}: " + ("a steal" if kind == "fell" else "too early, they say" if kind == "reach" else "they like it" if by > 1 else "fine"))
        if not any(q["text"] == x["text"] for x in n["feed"][-many:] for q in n["said"]):
            n["said"] += [{k: x[k] for k in ("handle", "text", "no")} for x in n["feed"][-many:] if x["who"] in ("fan", "fan2")][:1]
        n["calls"][pid] = {"id": pid, "name": f["name"], "no": no, "said": "", "text": ""}
        first = [x for x in d.get("completed_picks") or [] if str(x.get("team_id")) == uid and int(x["overall_pick"]) < no]
        n["calls"][pid]["passed"] = len(first)      # men you took ahead of him, so he knows what "first on our list" is worth
    elif pid in wish and rnd <= 3 and n["lost"] < 2:       # they only mourn two of them
        nxt = next((int(x.get("overall_pick") or 0) for x in (d.get("draft_order") or [])[no:] if str(x.get("team_id")) == uid), 0)
        if nxt and nxt - no <= 14:
            n["lost"] += 1
            post("stolen", uid)
            _mood(n, -3.0 if rnd == 1 else -1.5, f"{f['last']} went to the {club} just before you")
    nxt = next(iter((d.get("draft_order") or [])[no:no + 1]), None)
    if nxt and int(nxt.get("round") or rnd) != rnd:
        post("round", only="desk" if r.random() < 0.5 else "joke")
    n["feed"] = n["feed"][-60:]
    n["floor"] = None
    if d.get("draft_completed"):
        finish(s)


def _mood(n: Dict[str, Any], by: float, why: str) -> None:
    n["mood"] = round(max(0.0, min(100.0, n["mood"] + by)), 1)
    n["why"] = ([{"by": round(by, 1), "text": why}] + n["why"])[:12]


# ------------------------------------------------------------------ word on the floor
def floor(s: Any) -> List[Dict[str, Any]]:
    """Clubs before your next pick that want a man on your shortlist."""
    d, n, uid = _ds(s), night(s), _uid(s)
    order, now = d.get("draft_order") or [], int(d.get("overall_pick") or 1)
    if d.get("draft_completed") or not order or now > len(order):
        return []
    owners = [str(x.get("team_id")) for x in order]
    nxt = next((i + 1 for i in range(now - 1, len(order)) if owners[i] == uid), 0)
    wish = _shortlist(s)
    sig = [now, nxt, owners[now - 1:nxt], sorted(wish)]
    if n["floor"] and n["floor"]["sig"] == sig:
        return n["floor"]["rows"]
    rows: List[Dict[str, Any]] = []
    if nxt and nxt > now:
        from services.draft_team_identity import score_available_for_team
        from services.franchise_entry_draft import _draft_live_eligible, _ensure_draft_cache
        from services.franchise_sim import get_cached_draft_class_rankings

        board = get_cached_draft_class_rankings(s, s.sim)
        cache, av = _ensure_draft_cache(s, board), _draft_live_eligible(s, d, board)
        names = {str(e.get("key")): e for e in av}
        mine = [k for k in wish if k in names]
        seen = set()
        for i in range(now - 1, min(nxt - 1, now + 11)) if mine else ():
            tid = owners[i]
            if (tid,) in seen:
                continue
            seen.add((tid,))
            top = [str(e.get("key")) for _, e, _ in score_available_for_team(s, tid, i + 1, av, cache, entries=board.get("entries"))[:4]]
            for k in [k for k in mine if k not in [x["id"] for x in rows]]:      # one rumour a man, the nearest club
                r = random.Random(zlib.crc32(f"{getattr(s, 'session_id', '')}|floor|{d.get('draft_year')}|{tid}|{k}".encode()))
                real = k in top[:3] if i > now - 1 else k == top[0]
                if (real and r.random() > WRONG) or (not real and r.random() < WRONG * 0.12):
                    rows.append({"id": k, "name": str(names[k].get("name")), "tid": tid, "club": _club(getattr(_teams(s).get(tid), "name", "")), "no": i + 1, "hot": not real or k == top[0],
                                 "text": "have him at the top of their page." if not real or k == top[0] else "keep saying his name."})
                    break
    n["floor"] = {"sig": sig, "rows": rows[:3]}
    return rows[:3]


def green_room(s: Any) -> List[Dict[str, Any]]:
    d, n = _ds(s), night(s)
    if not n["room"]:
        n["room"] = [{"id": str(e.get("key")), "name": str(e.get("name")), "pos": str(e.get("position")), "rank": i + 1} for i, e in enumerate((d.get("public_draft_board") or [])[:16])]
    now, got = int(d.get("overall_pick") or 1), {str(p.get("prospect_id")): p for p in d.get("completed_picks") or []}
    out = []
    for x in n["room"]:
        p = got.get(x["id"])
        late = now - x["rank"]
        out.append({**x, "no": p["overall_pick"] if p else None, "tid": str(p["team_id"]) if p else "", "late": 0 if p else max(0, late),
                    "text": f"#{p['overall_pick']}" if p else "looking at the floor" if late >= 15 else "has stopped smiling" if late >= 8 else "checks his phone" if late >= 3 else "waiting"})
    return out


# ------------------------------------------------------------------ the draft card
def questions(s: Any) -> List[Dict[str, Any]]:
    d = _ds(s)
    top = (d.get("public_draft_board") or [])[:60]
    if len(top) < 40:
        return []
    r = random.Random(zlib.crc32(f"{getattr(s, 'session_id', '')}|card|{d.get('draft_year')}".encode()))
    man = r.choice(top[8:14])
    dee = sum(str(e.get("position")) == "D" for e in top[:10])
    return [{"key": "first", "q": "Who goes first?", "opts": [{"key": str(e["key"]), "name": str(e["name"])} for e in top[:3]] + [{"key": "other", "name": "Somebody else"}]},
            {"key": "man", "q": f"Is {man['name']} gone after ten picks?", "id": str(man["key"]), "opts": [{"key": "yes", "name": "Yes, top ten"}, {"key": "no", "name": "No, later"}]},
            {"key": "dee", "q": "How many defencemen in the first ten?", "line": dee, "opts": [{"key": "less", "name": f"Fewer than {dee}" if dee > 1 else "None"}, {"key": "same", "name": f"Exactly {dee}"}, {"key": "more", "name": f"More than {dee}"}] if dee else [{"key": "same", "name": "None"}, {"key": "more", "name": "One or more"}]},
            {"key": "goalie", "q": "Does a goalie go in round one?", "opts": [{"key": "yes", "name": "Yes"}, {"key": "no", "name": "No"}]}]


def _answers(s: Any) -> Dict[str, str]:
    P = {int(p["overall_pick"]): p for p in _ds(s).get("completed_picks") or []}
    Q = {q["key"]: q for q in questions(s)}
    out: Dict[str, str] = {}
    if 1 in P and Q:
        k = str(P[1]["prospect_id"])
        out["first"] = k if k in [o["key"] for o in Q["first"]["opts"]] else "other"
    if Q and 10 in P:
        ten = [P[i] for i in range(1, 11) if i in P]
        out["man"] = "yes" if any(str(p["prospect_id"]) == Q["man"]["id"] for p in ten) else "no"
        n = sum(str(p.get("position")) == "D" for p in ten)
        out["dee"] = "same" if n == Q["dee"]["line"] else "more" if n > Q["dee"]["line"] else "less"
    one = [p for p in P.values() if int(p.get("round") or 0) == 1]
    if any(str(p.get("position")) == "G" for p in one):
        out["goalie"] = "yes"
    elif any(int(p.get("round") or 0) == 2 for p in P.values()):
        out["goalie"] = "no"
    return out


def card(s: Any) -> Dict[str, Any]:
    n, ans = night(s), _answers(s)
    open_ = not (_ds(s).get("completed_picks") or []) and not _ds(s).get("draft_completed")
    rows = [{**{k: v for k, v in q.items() if k not in ("id", "line")}, "mine": n["card"].get(q["key"], ""), "right": None if q["key"] not in ans or not n["card"].get(q["key"]) else n["card"][q["key"]] == ans[q["key"]],
             "is": next((o["name"] for o in q["opts"] if o["key"] == ans.get(q["key"])), "")} for q in questions(s)]
    hit = sum(x["right"] is True for x in rows)
    return {"open": open_, "rows": rows, "hit": hit, "prize": PRIZE, "all": ALL, "won": hit * PRIZE + (ALL if rows and hit == len(rows) else 0)}


# ------------------------------------------------------------------ the end of the night
def finish(s: Any) -> None:
    n, d = night(s), _ds(s)
    if n.get("end") or not d.get("draft_completed"):
        return
    c = card(s)
    if c["won"]:
        s.scouting_prize = {"season": int(getattr(s, "season_calendar_year", 0) or 0) + 1, "amount": c["won"]}
    fans = round((n["mood"] - 50) / 10, 1)
    n["end"] = {"fans": fans, "won": c["won"]}
    if abs(fans) >= 0.5:
        from services.allstar import _fans

        _fans(s, _uid(s), fans)
    from services import war_room

    try:
        war_room.settle(s)
    except Exception:
        _log.exception("war room not settled")
    n["end"]["paper"] = _paper(s, n)


def _paper(s: Any, n: Dict[str, Any]) -> Dict[str, Any]:
    d, uid = _ds(s), _uid(s)
    mine = [p for p in d.get("completed_picks") or [] if str(p.get("team_id")) == uid]
    club = _club(getattr(_teams(s).get(uid), "name", ""))
    m = n["mood"]
    if not mine:
        head, text = f"{club} sit out the draft", "You did not make a single pick. The fans went home early."
    else:
        best = max(mine, key=lambda p: (int(p["overall_pick"]) - int(p.get("final_rank") or p["overall_pick"])) / max(5, int(p["overall_pick"])))
        odd = min(mine, key=lambda p: (int(p["overall_pick"]) - int(p.get("final_rank") or p["overall_pick"])) / max(5, int(p["overall_pick"])))
        g = int(best["overall_pick"]) - int(best.get("final_rank") or 0)
        o = int(odd.get("final_rank") or 0) - int(odd["overall_pick"])
        head = f"{club} win the night" if m >= 66 else f"{_last(mine[0]['prospect_name'])} makes {club} fans smile" if m >= 56 else f"{club} leave fans scratching their heads" if m <= 38 else f"{club} trust their own list" if m <= 46 else f"{_last(mine[0]['prospect_name'])} leads the new {club}"
        text = f"You took {len(mine)} {'man' if len(mine) == 1 else 'men'}, {mine[0]['prospect_name']} first at #{mine[0]['overall_pick']}."
        if g >= max(5, int(best["overall_pick"]) * 0.3):
            text += f" {best['prospect_name']} at #{best['overall_pick']} was the bargain: number {best['final_rank']} on the public list."
        if o >= max(5, int(odd["overall_pick"]) * 0.3) and odd is not best:
            text += f" Nobody understood {odd['prospect_name']} at #{odd['overall_pick']}, number {odd['final_rank']} on the public list."
    lines = ((getattr(s, "war_room", None) or {}).get("last") or {}).get("lines") or []
    quotes = n["said"][:3]
    return {"head": head, "text": text, "quotes": quotes, "lines": lines, "picks": [{"no": p["overall_pick"], "name": p["prospect_name"], "pos": p.get("position"), "rank": p.get("final_rank")} for p in mine]}


# ------------------------------------------------------------------ after the summer
def tick(s: Any) -> None:
    """A man was promised a job in October. Is he here?"""
    P = getattr(s, "draft_promises", None)
    if not P or str(getattr(s, "phase", "")) != "regular" or str(getattr(s, "offseason_stage", "") or "") or int(getattr(s, "calendar_cursor", 0) or 0) < PROMISE_DAY:
        return
    season = int(getattr(s, "season_calendar_year", 0) or 0)
    due = [x for x in P if x["season"] <= season]
    if not due:
        return
    s.draft_promises = [x for x in P if x["season"] > season]
    from services.hockey_schools import _find
    from services.user_season_alerts import _popup

    men, team = _find(s), _teams(s).get(_uid(s))
    here = {str(getattr(p, "id", "") or getattr(getattr(p, "identity", None), "id", "")) for p in getattr(team, "roster", None) or []}
    for x in due:
        got = men.get(x["id"])
        if not got or str(got[1]) != _uid(s):
            continue
        p, kept = got[0], x["id"] in here or any(q is got[0] for q in getattr(team, "roster", None) or [])
        _feel(p, morale=0.12 if kept else -0.22, coach_relationship=0.08 if kept else -0.18)
        _popup(s, f"draftpromise-{x['id']}-{season}", {"headline": f"{x['name']} got the job" if kept else f"You promised {x['name']} a job", "source_label": "Draft night", "theme": "success" if kept else "warning", "event_type": "draft_promise",
                                                        "summary": "You kept your draft night promise." if kept else "You broke your draft night promise.", "body": "On draft night you told him there was a job for him in October. He is here, and he has not forgotten it." if kept else "On draft night you told him there was a job for him in October. It is October, and he is not on your team. He has not forgotten it."})


def _feel(p: Any, **by: float) -> None:
    ps = getattr(p, "psych", None)
    for k, v in by.items():
        if ps is not None and hasattr(ps, k):
            setattr(ps, k, max(0.0, min(1.0, float(getattr(ps, k) or 0.5) + v)))


# ------------------------------------------------------------------ the desk
def payload(s: Any) -> Dict[str, Any]:
    n, d = night(s), _ds(s)
    if not d.get("draft_started"):
        return {}
    if d.get("draft_completed"):
        finish(s)
    try:
        fl = floor(s)
    except Exception:
        _log.exception("floor talk failed")
        fl = []
    call = next((x for x in reversed(list(n["calls"].values())) if not x["said"]), None)
    guys = []
    W = getattr(s, "war_room", None) or {}
    if int(W.get("year") or 0) == int(d.get("draft_year") or 0):
        got = {str(p.get("prospect_id")): p for p in d.get("completed_picks") or []}
        guys = [{"id": g["id"], "name": g["name"], "scout": g["scout"]["name"], "rank": g["rank"], "why": g["why"], "gone": got[g["id"]]["overall_pick"] if g["id"] in got else None} for g in W.get("guys") or []]
    return {"mood": round(n["mood"]), "why": n["why"][:5], "feed": list(reversed(n["feed"])), "booth": n["booth"][-1] if n["booth"] else None, "floor": fl, "room": green_room(s), "card": card(s), "guys": guys,
            "call": {k: v for k, v in call.items() if k != "passed"} if call else None, "said": [x for x in n["calls"].values() if x["said"]][-1:], "calls": [{"key": k, "name": a, "text": b} for k, (a, b) in CALLS.items()], "end": n["end"], "host": HOST, "expert": EXPERT}


def act(s: Any, body: Dict[str, Any]) -> Dict[str, Any]:
    n, d, what = night(s), _ds(s), str(body.get("what") or "")
    if not d.get("draft_started"):
        raise ValueError("The draft has not started.")
    if what == "card":
        c = card(s)
        q = next((x for x in c["rows"] if x["key"] == body.get("q")), None)
        if not c["open"]:
            raise ValueError("The first pick is in. Your card is closed.")
        if q is None or body.get("key") not in [o["key"] for o in q["opts"]]:
            raise ValueError("Pick one of the answers.")
        n["card"][q["key"]] = str(body["key"])
        return {"ok": True}
    if what == "voice":
        from services import live_tts

        b = n["booth"][-1] if n["booth"] else None
        return {"ok": True, "keys": [live_tts.request_clip(x["text"], "en", "pbp" if i == 0 else "color", "build" if i == 0 else "calm") for i, x in enumerate(b["lines"])] if b else []}
    if what == "call":
        from services.war_room import _rng
        from services.hockey_schools import _find

        x, key = n["calls"].get(str(body.get("id"))), str(body.get("key") or "")
        if x is None or x["said"] or key not in CALLS:
            raise ValueError("You already called him.")
        got = _find(s).get(x["id"])
        p, L = (got[0] if got else None), _last(x["name"])
        tr = getattr(p, "traits", None)
        calm = float(getattr(tr, "patience", 0.5) or 0.5) - 0.5 * float(getattr(tr, "ambition", 0.5) or 0.5)
        if key == "job":
            _feel(p, morale=0.12, confidence_level=0.10)
            s.draft_promises = [*(getattr(s, "draft_promises", None) or []), {"id": x["id"], "name": x["name"], "season": int(getattr(s, "season_calendar_year", 0) or 0) + 1}]
            t = f"{L} shouts it to his whole family. He expects to be on your team in October."
        elif key == "time":
            _feel(p, morale=0.07 if calm >= 0.2 else -0.03, coach_relationship=0.08)
            t = f"{L} sounds relieved. He was afraid of being rushed." if calm >= 0.2 else f"{L} goes quiet. He wanted to hear that you need him now."
        elif x["passed"]:
            _feel(p, morale=-0.10, coach_relationship=-0.10)
            t = f"{L} laughs, but not nicely. He watched you take {x['passed']} {'man' if x['passed'] == 1 else 'men'} before him."
        else:
            _feel(p, morale=0.14, coach_relationship=0.10)
            t = f"{L} can't speak for a moment. You took him first, so he believes you."
        x["said"], x["text"] = key, t
        return {"ok": True, "message": t}
    raise ValueError("Unknown draft night action.")
