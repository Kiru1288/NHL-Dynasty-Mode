"""The war room: what to do before the draft, and the people who argue about it.

The plan      pick one way to draft. For each of your picks you get three names: who should be there, who might fall, who is safe.
The argument  two of your scouts disagree about one man near your pick. Back one, or pay to send both again.
His one man   every scout may shout for one prospect a year. Draft him and that scout works harder for you.
Stories       something is said about a prospect. Find out if it is true before the whole league hears it.
Tips          people outside hockey tell you about boys nobody has seen. Some of them have an eye, some do not.
Mock draft    a reporter's guess at round one, five times a season. After the draft he is graded.

Nothing here shows a hidden number. Scouts are wrong as often as their accuracy says, and every call they make is
remembered (``record``), so after two drafts you know whose word is worth something. What was true comes out at the draft.

State: ``session.war_room`` = {"year", "plan", "args", "guys", "stories", "tips", "mocks", "public", "log", "record", "sources", "loyal", "last"}.
"""
from __future__ import annotations

import logging
import math
import random
import zlib
from typing import Any, Dict, List, Optional, Tuple

_log = logging.getLogger(__name__)

PLANS = {
    "best": ("Take the best man left", "Ignore position. Talent wins."),
    "need": ("Fill our holes", "Positions you are short at come first."),
    "swing": ("Swing big", "The highest ceiling, whatever the risk."),
    "safe": ("Play it safe", "Low risk, close to the NHL."),
}
ARG_DAYS = (45, 100, 150)
STORY_DAYS = (38, 80, 125)
TIP_DAYS = (25, 65, 110, 155)
MOCK_DAYS = (30, 75, 120, 160, 195)
GUY_DAY = 95
BREAKS = 188                # from here every story is public
LOOK, ASK, BOTH, TIP = 35_000, 0, 45_000, 20_000
LOOK_DAYS, ASK_DAYS, BOTH_DAYS, TIP_DAYS_OUT = 10, 3, 12, 7
ASK_RIGHT = 0.68
LOYAL = 1.15                # how much faster a scout works after you drafted his man
WRITER = "Theo Laine"

SKILL = {
    "skating": ("nobody in this class skates away from him", "he can't get away from anyone"),
    "shooting": ("that shot beats NHL goalies today", "his shot scares nobody"),
    "passing": ("he makes the men around him better", "the puck dies on his stick"),
    "defense": ("he already defends like a pro", "he stops working without the puck"),
    "physical": ("he wins his battles against grown men", "he gets pushed off the puck too easily"),
    "hockey_iq": ("he reads the play before it happens", "he is always one second late"),
    "compete": ("he never takes a shift off", "he disappears for whole periods"),
    "poise": ("nothing rattles him", "he panics under pressure"),
}

# key: (what you hear, the question, when it is true, when it is not, how the other clubs move him once it is public, rule)
# rule "coin" is about the man himself and really changes him; "over"/"under" follow his hidden ceiling.
STORIES = {
    "knee": ("A trainer in {town} says {last} has had his knee drained twice this season.", "Is his knee bad?",
             "The knee is bad. He will lose time to it.", "His knee is fine. It was a bruise.", -0.32, "coin"),
    "coach": ("{last} and his coach have not spoken for two weeks.", "Is he hard to coach?",
              "He is hard to coach. Three people said the same thing.", "The coach is the problem. Every teammate stands behind {last}.", -0.26, "coin"),
    "night": ("Two people saw {last} out at three in the morning, the night before a game.", "Does he look after himself?",
              "It is a habit. He does not live like a pro.", "It was his cousin's wedding. His club knew about it.", -0.28, "coin"),
    "away": ("{last} missed two weeks. His club will not say why.", "Has he lost interest?",
             "He was thinking about quitting. He is not sure he wants this.", "His grandfather died, and he ran the farm for two weeks. Then he scored on his first shift back.", -0.24, "coin"),
    "clip": ("A goal by {last} has four million views. Everybody talks about him now.", "Is he really that good?",
             "The rest of his game is as good as the clip.", "It was one good night. The rest of his game is ordinary.", 0.34, "over"),
    "wrist": ("{last} has been playing with a cracked wrist for weeks and told nobody.", "Is he better than he looks?",
              "It is true. With a healthy wrist he is clearly better than his ranking.", "The wrist healed weeks ago. What you see is what you get.", 0.0, "under"),
    "old": ("Your old scout works for the {rival} now. He tells everyone to stay away from {last}.", "Is he right about him?",
            "He is right. {last} is ranked too high.", "He is lying. The {rival} want {last} for themselves.", -0.25, "against"),
}
SOURCES = (
    ("Walt Brannigan", "drives a team bus", "I have driven that team for nineteen years."),
    ("Ingrid Solheim", "rents rooms to players", "He lives in my house. I see how he works."),
    ("Marcel Fontaine-Roy", "used to play goal", "I faced him all summer. He beat me clean."),
    ("Desi Okoro", "makes the ice", "He is the first one in and the last one off."),
    ("Petr Havlicek", "teaches sport at his school", "I have taught thirty years. This one is different."),
)


# ------------------------------------------------------------------ small things
def _F():
    from services import franchise_scouting as F

    return F


def _uid(s: Any) -> str:
    return str(getattr(s, "user_team_id", "") or "")


def _day(s: Any) -> int:
    return int(getattr(s, "calendar_cursor", 0) or 0)


NEW_YEAR = ("next_season_reveal", "preseason_start")     # the summer after the draft: a new class, nothing is late yet


def _off(s: Any) -> bool:
    """The season is over and this year's draft is next."""
    if str(getattr(s, "offseason_stage", "") or "") in NEW_YEAR:
        return False
    return bool(str(getattr(s, "offseason_stage", "") or "")) or str(getattr(s, "phase", "")) not in ("regular", "preseason")


def _year(s: Any) -> int:
    return int(getattr(s, "season_calendar_year", 0) or 0) + (2 if getattr(s, "draft_completed", False) else 1)


def _teams(s: Any) -> Dict[str, Any]:
    return {str(k): v for k, v in (getattr(s, "team_by_id", None) or {}).items()}


def _rng(s: Any, *k: Any) -> random.Random:
    return random.Random(zlib.crc32(f"{getattr(s, 'session_id', '')}|war|{k}".encode()))


def _last(n: str) -> str:
    return str(n or "").split(" ", 1)[-1]


def _entries(s: Any) -> List[Dict[str, Any]]:
    return _F()._draft_entries(s, background=True)


def _rank(e: Dict[str, Any]) -> int:
    return int(e.get("rank") or 999)


def _truth(s: Any, pid: str) -> Tuple[float, float]:
    r = _F()._private_record(s, pid)
    return float(r.get("true_ovr") or 0), float(r.get("true_potential") or 0)


def _usual(s: Any, E: List[Dict[str, Any]], rank: int) -> float:
    """What men ranked around here really turn into."""
    v = sorted(x for x in (_truth(s, str(e["key"]))[1] for e in E[max(0, rank - 13):rank + 12]) if x)
    return v[len(v) // 2] if v else 75.0


def _card(e: Dict[str, Any]) -> Dict[str, Any]:
    return {"id": str(e.get("key")), "name": str(e.get("name") or ""), "pos": str(e.get("position") or ""), "rank": _rank(e),
            "club": str(e.get("team_name") or ""), "league": str(e.get("league_display") or e.get("league") or ""), "country": str(e.get("country_code") or "")}


def _scouts(s: Any) -> List[Dict[str, Any]]:
    return _F()._scout_pool(s)


def _money(s: Any) -> Tuple[Dict[str, Any], float]:
    F = _F()
    st = F._ensure_scouting_state(s)
    F.sync_desk_budget(s)
    return st, float(st.get("budget") or 0) - float(st.get("used_budget") or 0)


def _pay(s: Any, label: str, cost: float) -> None:
    st, left = _money(s)
    if cost > left:
        raise ValueError(f"That costs ${cost:,.0f} and your scouts have ${max(0, left):,.0f} left.")
    if cost:
        _F()._spend(s, st, label, cost)


def _overlay(s: Any, pid: str, grow: float = 0.0, note: str = "", **patch: Any) -> None:
    F = _F()
    st = F._ensure_scouting_state(s)
    ov = F._prospect_overlay(st, pid)
    if grow:
        patch["scouted_percentage"] = round(min(100.0, max(float(ov.get("scouted_percentage") or 0), 0.0) + grow), 1)
    if note:
        patch["notes"] = (list(ov.get("notes") or []) + [note])[-8:]
    F._set_prospect_overlay(st, pid, patch)
    try:
        from services.franchise_sim import invalidate_session_payload_caches

        invalidate_session_payload_caches(s, "scouting_action")
    except Exception:
        _log.debug("cache not cleared", exc_info=True)


def state(s: Any) -> Dict[str, Any]:
    st = getattr(s, "war_room", None)
    if not isinstance(st, dict):
        st = s.war_room = _fresh(_year(s))
    if st["year"] != _year(s):
        settle(s)
        new = _fresh(_year(s))
        new.update({k: st[k] for k in ("plan", "record", "sources", "loyal", "last")})
        st = s.war_room = new
    return st


def _fresh(year: int) -> Dict[str, Any]:
    return {"year": year, "plan": "", "args": [], "guys": [], "stories": [], "tips": [], "mocks": [], "public": {}, "log": [],
            "record": {}, "sources": {}, "loyal": {}, "last": None, "done": []}


def _busy(st: Dict[str, Any]) -> set:
    return {x["id"] for k in ("args", "stories", "tips") for x in st[k]}


# ------------------------------------------------------------------ read by the rest of the game
def shift(s: Any, tid: Any, pid: Any) -> float:
    """Every computer club's board: how far a public story moves a man. Sharp staffs see through a false one."""
    st = getattr(s, "war_room", None)
    x = st["public"].get(str(pid)) if isinstance(st, dict) and st.get("year") == _year(s) else None
    if not x:
        return 0.0
    if x["true"]:
        return x["by"]
    try:
        nose = float(_F().get_team_scouting_profile(s, str(tid)).get("red_flag_detection", 0.5))
    except Exception:
        nose = 0.5
    return x["by"] * (1.0 - 0.75 * max(0.0, min(1.0, nose)))


def speed(s: Any, sid: Any) -> float:
    st = getattr(s, "war_room", None)
    return LOYAL if isinstance(st, dict) and int(st["loyal"].get(str(sid)) or 0) >= int(getattr(s, "season_calendar_year", 0) or 0) else 1.0


# ------------------------------------------------------------------ the calendar
def tick(s: Any) -> None:
    if _uid(s) not in _teams(s):
        return
    st, day = state(s), _day(s)
    if getattr(s, "draft_completed", False):
        return
    late = _off(s)
    want = [("arg", i) for i, d in enumerate(ARG_DAYS) if day >= d or late] + [("story", i) for i, d in enumerate(STORY_DAYS) if day >= d or late] \
        + [("tip", i) for i, d in enumerate(TIP_DAYS) if day >= d and not late] + ([("guys", 0)] if day >= GUY_DAY or late else []) \
        + [("mock", i) for i, d in enumerate(MOCK_DAYS) if day >= d or late]
    todo = [w for w in want if list(w) not in st["done"]]
    if todo:
        # The daily prospect update calls this. Asking it for fresh stats here would start it again, forever.
        was = getattr(s, "_defer_prospect_sync", False)
        s._defer_prospect_sync = True
        try:
            E = _entries(s)
        finally:
            s._defer_prospect_sync = was
        if len(E) < 60:
            return
        mocks = [w for w in todo if w[0] == "mock"]
        for kind, i in todo:
            st["done"].append([kind, i])
            if kind == "mock" and (kind, i) != mocks[-1]:
                continue
            try:
                {"arg": _new_argument, "story": _new_story, "tip": _new_tip, "guys": _new_guys, "mock": _new_mock}[kind](s, st, E, i)
            except Exception:
                _log.exception("war room %s failed", kind)
    for a in st["args"]:
        if a["did"] == "both" and not a["answer"] and (day >= a["back"] or late):
            _both_back(s, a)
    for t in st["tips"]:
        if t["did"] == "check" and not t["answer"] and (day >= t["back"] or late):
            _tip_back(s, st, t)
    for x in st["stories"]:
        if x["did"] in ("look", "ask") and not x["answer"] and (day >= x["back"] or late):
            _story_back(s, x)
        if not x["out"] and (day >= BREAKS or late):
            x["out"] = True
            if x["by"]:
                st["public"][x["id"]] = {"by": x["by"], "true": x["true"] if x["key"] != "old" else not x["lie"]}
                _say(s, st, f"Everybody has heard it now: {x['text']}")


def _say(s: Any, st: Dict[str, Any], text: str) -> None:
    st["log"] = ([{"day": _day(s), "text": text}] + st["log"])[:20]


def _pop(s: Any, key: str, head: str, body: str) -> None:
    try:
        from services.user_season_alerts import _popup

        _popup(s, f"war:{state(s)['year']}:{key}", {"headline": head, "summary": body, "body": body, "source_label": "War room", "theme": "warning", "event_type": "war_room", "actions": [{"id": "open_war", "label": "Open the war room"}]})
    except Exception:
        _log.debug("war room popup failed", exc_info=True)


# ------------------------------------------------------------------ the argument
def _reads(s: Any, scouts: List[Dict[str, Any]], pid: str, pot: float) -> List[Tuple[int, Dict[str, Any]]]:
    F = _F()
    return sorted(((F._scout_read(s, sc, pot, "visit", f"{pid}|war|{sc['id']}") or 0, sc) for sc in scouts), key=lambda x: x[0])


def _case(s: Any, sc: Dict[str, Any], pid: str, good: bool) -> str:
    sk = _F()._private_record(s, pid).get("skills") or {}
    v = sorted((float(sk[k]) + _rng(s, pid, sc["id"], k).uniform(-6, 6), k) for k in SKILL if sk.get(k) is not None)
    if not v:
        return "I have seen enough." if good else "I have seen enough of him."
    return SKILL[v[-1][1]][0] if good else SKILL[v[0][1]][1]


def _new_argument(s: Any, st: Dict[str, Any], E: List[Dict[str, Any]], i: int) -> None:
    scouts = [x for x in _scouts(s) if str(x.get("region")) != "Goaltending"]
    if len(scouts) < 2:
        return
    pick = _F()._projected_pick(s)
    pool = [e for e in E if (abs(_rank(e) - pick) <= 14 or 28 <= _rank(e) <= 75) and str(e.get("position")) != "G" and str(e["key"]) not in _busy(st)]
    # who is right must not follow from who is loud: half the arguments are about a man worth it
    up = _rng(s, st["year"], "arg", i).random() < 0.5
    pool = [e for e in pool if (_truth(s, str(e["key"]))[1] >= _usual(s, E, _rank(e))) == up] or pool
    best = None
    for e in pool:
        r = _reads(s, scouts, str(e["key"]), _truth(s, str(e["key"]))[1])
        gap = r[-1][0] - r[0][0] - 0.12 * abs(_rank(e) - pick)
        if best is None or gap > best[0]:
            best = (gap, e, r[-1][1], r[0][1])
    if best is None:
        return
    _, e, yes, no = best
    pid = str(e["key"])
    good = _truth(s, pid)[1] >= _usual(s, E, _rank(e))
    st["args"].append({**_card(e), "at": _day(s), "yes": _who(s, yes), "no": _who(s, no), "good": good, "did": "", "back": 0, "answer": "", "end": "",
                       "for": _case(s, yes, pid, True), "against": _case(s, no, pid, False)})


def _who(s: Any, sc: Dict[str, Any]) -> Dict[str, Any]:
    F = _F()
    return {"id": str(sc["id"]), "name": str(sc["name"]), "is": F.SCOUT_PERSONALITIES[F._scout_personality(s, sc)]["label"]}


def _both_back(s: Any, a: Dict[str, Any]) -> None:
    right = _rng(s, a["id"], "both").random() < 0.88
    says = a["good"] if right else not a["good"]
    a["answer"] = "good" if says else "bad"
    _overlay(s, a["id"], 25.0, f"Both scouts went back: {'worth more than his ranking' if says else 'not worth his ranking'}.", **({"target": True, "do_not_draft": False} if says else {"target": False}))


# ------------------------------------------------------------------ every scout's one man
def _new_guys(s: Any, st: Dict[str, Any], E: List[Dict[str, Any]], i: int) -> None:
    F, taken = _F(), set()
    band = E[14:210]
    usual = {}
    for sc in sorted(_scouts(s), key=lambda x: -float(x.get("accuracy") or 0)):
        spec, best = str(sc.get("region") or ""), None
        up = _rng(s, st["year"], "guy", sc["id"]).random() < max(0.35, min(0.7, float(sc.get("accuracy") or 60) / 125))      # love makes a scout blind
        for e in band:
            pid, pos = str(e["key"]), str(e.get("position"))
            if pid in taken or (spec == "Goaltending") != (pos == "G"):
                continue
            if spec != "Goaltending" and (str(e.get("region") or "") or F._region_for_country(str(e.get("country") or ""))) != spec:
                continue
            k = _rank(e) // 10
            if k not in usual:
                usual[k] = _usual(s, E, _rank(e))
            true = _truth(s, pid)[1]
            if (true >= usual[k] + 2) != up:
                continue
            read = F._scout_read(s, sc, true, "visit", f"{pid}|guy|{sc['id']}") or 0
            v = read - usual[k] - _rank(e) * 0.02
            if best is None or v > best[0]:
                best = (v, e)
        if best:
            e = best[1]
            taken.add(str(e["key"]))
            st["guys"].append({**_card(e), "scout": _who(s, sc), "why": _case(s, sc, str(e["key"]), True), "good": _truth(s, str(e["key"]))[1] >= usual[_rank(e) // 10] + 2, "end": ""})
            _overlay(s, str(e["key"]), 12.0, f"{sc['name']} wants this man more than anyone else.")
    if st["guys"]:
        _pop(s, "guys", "Every scout named one man", "Each of your scouts would fight for one prospect. " + " ".join(f"{g['scout']['name']}: {g['name']}, number {g['rank']}." for g in st["guys"]))


# ------------------------------------------------------------------ stories
def _new_story(s: Any, st: Dict[str, Any], E: List[Dict[str, Any]], i: int) -> None:
    r = _rng(s, st["year"], "story", i)
    key = r.choice([k for k in STORIES if k not in [x["key"] for x in st["stories"]]])
    text, ask, yes, no, by, rule = STORIES[key]
    pick = _F()._projected_pick(s)
    pool = [e for e in E if (4 <= _rank(e) <= 60) and str(e["key"]) not in _busy(st) and not (key == "wrist" and str(e.get("position")) == "G")]
    if key == "old":
        pool = [e for e in pool if _rank(e) <= 32]
    pool.sort(key=lambda e: abs(_rank(e) - pick) + r.random() * 16)
    if not pool:
        return
    e = pool[r.randrange(min(6, len(pool)))]
    pid = str(e["key"])
    gap = _truth(s, pid)[1] - _usual(s, E, _rank(e))
    true = r.random() < 0.45 if rule == "coin" else gap >= 0 if rule == "over" else gap >= 2 if rule == "under" else gap < 0
    rival = r.choice([t for t in _teams(s) if t != _uid(s)])
    said = {"last": _last(e.get("name")), "town": str(e.get("team_name") or "his town").rsplit(" ", 1)[0], "rival": str(getattr(_teams(s)[rival], "name", "") or "").split(" ")[-1]}
    if rule == "coin" and true:
        _mark(s, pid, key)
    if key == "clip" and true:
        by = 0.12
    st["stories"].append({**_card(e), "key": key, "text": text.format(**said), "q": ask, "yes": yes.format(**said), "no": no.format(**said), "true": bool(true), "lie": key == "old" and not true,
                          "by": by, "at": _day(s), "did": "", "back": 0, "answer": "", "sure": False, "out": False, "end": "", "good": (key in ("clip", "wrist")) == bool(true)})

    x = st["stories"][-1]
    _pop(s, f"story{i}", f"You heard something about {x['name']}", f"{x['text']} He is number {x['rank']} on the public list. Nobody else knows yet.")


def _mark(s: Any, pid: str, key: str) -> None:
    """The bad news is true: he really is that man."""
    from services.draft_rumours import _player

    p = _player(s, pid)
    if p is None:
        return
    tr, ps = getattr(p, "traits", None), getattr(p, "psych", None)
    if key == "coach":
        if tr is not None:
            tr.coachability = max(0.05, float(getattr(tr, "coachability", 0.5) or 0.5) * 0.5)
        if ps is not None:
            ps.coach_relationship = 0.2
    elif key == "night" and tr is not None:
        tr.work_ethic = max(0.05, float(getattr(tr, "work_ethic", 0.5) or 0.5) * 0.65)
    elif key == "away" and tr is not None:
        tr.competitiveness = max(0.1, float(getattr(tr, "competitiveness", 0.5) or 0.5) * 0.65)
    elif key == "knee":
        from app.sim_engine.world.durability import KEY, get_durability

        setattr(p, KEY, max(0.15, get_durability(p) * 0.6))      # hurt more often, for good


def _story_back(s: Any, x: Dict[str, Any]) -> None:
    sure = x["did"] == "look"
    right = sure or _rng(s, x["id"], "ask").random() < ASK_RIGHT
    says = x["true"] if right else not x["true"]
    x["answer"], x["sure"] = "yes" if says else "no", sure
    _overlay(s, x["id"], 18.0 if sure else 5.0, (x["yes"] if says else x["no"]) + ("" if sure else " That is his own word."))


# ------------------------------------------------------------------ tips
def _source(s: Any, st: Dict[str, Any], i: int) -> Dict[str, Any]:
    n = SOURCES[(st["year"] + i * 2) % len(SOURCES)]
    x = st["sources"].setdefault(n[0], {"right": 0, "all": 0, "eye": round(_rng(s, "eye", n[0]).choice((0.15, 0.35, 0.5, 0.65, 0.85)), 2)})
    return {"name": n[0], "job": n[1], "line": n[2], "eye": x["eye"]}


def _new_tip(s: Any, st: Dict[str, Any], E: List[Dict[str, Any]], i: int) -> None:
    src, r = _source(s, st, i), _rng(s, st["year"], "tip", i)
    real = r.random() < src["eye"]
    pool = [e for e in E[84:330] if str(e["key"]) not in _busy(st)]
    rows = [(_truth(s, str(e["key"]))[1], e) for e in pool]
    rows = [x for x in rows if (x[0] >= 84 if real else 60 <= x[0] < 77)] or rows
    pot, e = r.choice(rows)
    st["tips"].append({**_card(e), "from": src["name"], "job": src["job"], "line": src["line"], "real": pot >= 80, "at": _day(s), "did": "", "back": 0, "answer": "", "end": ""})


def _tip_back(s: Any, st: Dict[str, Any], t: Dict[str, Any]) -> None:
    t["answer"] = "good" if t["real"] else "bad"
    x = st["sources"][t["from"]]
    x["all"] += 1
    x["right"] += int(t["real"])
    _overlay(s, t["id"], 32.0, "Your scout went to see him: " + ("a find. Nobody else has him this high." if t["real"] else "a nice boy, not a pro."), **({"watchlist": True} if t["real"] else {}))


# ------------------------------------------------------------------ the mock draft
def _order(s: Any) -> List[str]:
    """Who owns each first-round pick today, worst club first."""
    F, live = _F(), (getattr(s, "draft_state", None) or {}).get("draft_order") or []
    if live and int((getattr(s, "draft_state", None) or {}).get("draft_year") or 0) == _year(s):
        return [str(x.get("team_id")) for x in live[:32]]
    reg = getattr(getattr(s.sim, "league", None), "draft_pick_registry", None) or {}
    own = {str(r.get("original_team_id")): str(r.get("current_owner_team_id") or r.get("original_team_id")) for r in (reg.values() if isinstance(reg, dict) else reg)
           if isinstance(r, dict) and int(r.get("year") or 0) == _year(s) and int(r.get("round") or 0) == 1}
    ids = sorted(_teams(s), key=lambda t: (F._team_standings_slot(s, t) or 99, zlib.crc32(t.encode())))
    return [own.get(t, t) for t in ids][:32]


def _new_mock(s: Any, st: Dict[str, Any], E: List[Dict[str, Any]], i: int) -> None:
    from services.franchise_entry_draft import calculate_team_needs

    r, left, rows, T = _rng(s, st["year"], "mock", i), list(E[:60]), [], _teams(s)
    want = {"Center Depth": ("C",), "Wing Depth": ("LW", "RW", "W"), "Right-Shot Defense": ("D",), "Goalie Pipeline": ("G",)}
    needs: Dict[str, set] = {}
    for n, tid in enumerate(_order(s), 1):
        if tid not in needs:
            needs[tid] = {p for x in calculate_team_needs(s, tid) for p in want.get(x["category"], ())}
        best = min(left[:12], key=lambda e: _rank(e) * (0.86 if str(e.get("position")) in needs[tid] else 1.0) * (1.6 if str(e.get("position")) == "G" and n < 20 else 1.0) * r.uniform(0.82, 1.18))
        left.remove(best)
        rows.append({**_card(best), "no": n, "tid": tid, "tname": str(getattr(T.get(tid), "name", "") or ""), "mine": tid == _uid(s)})
    was = {x["id"]: x["no"] for x in (st["mocks"][-1]["rows"] if st["mocks"] else [])}
    for x in rows:
        x["was"] = was.get(x["id"])
    st["mocks"] = (st["mocks"] + [{"day": _day(s), "rows": rows}])[-2:]


# ------------------------------------------------------------------ what was true comes out
def settle(s: Any) -> None:
    """Called when the draft is over. Everything that was said this year is checked."""
    st = getattr(s, "war_room", None)
    if not isinstance(st, dict) or st.get("settled"):
        return
    st["settled"] = True
    done = [p for p in ((getattr(s, "draft_state", None) or {}).get("completed_picks") or []) if int((getattr(s, "draft_state", None) or {}).get("draft_year") or 0) == st["year"]]
    got = {str(p.get("prospect_id")): p for p in done}
    lines: List[Dict[str, Any]] = []

    def where(pid: str) -> str:
        p = got.get(pid)
        return f"went #{p['overall_pick']} to the {_club(p['team_name'])}" if p else "was not drafted"

    def mark(sid: str, ok: bool) -> None:
        r = st["record"].setdefault(sid, [0, 0])
        r[0] += int(ok)
        r[1] += 1

    for a in st["args"]:
        mark(a["yes"]["id"], a["good"])
        mark(a["no"]["id"], not a["good"])
        w = a["yes"] if a["good"] else a["no"]
        a["end"] = f"{w['name']} was right. {a['name']} is {'better' if a['good'] else 'worse'} than his ranking, and {where(a['id'])}."
        lines.append({"kind": "argument", "good": None if not a["did"] else (a["answer"] == "good") == a["good"] if a["did"] == "both" else a["did"] == ("yes" if a["good"] else "no"), "text": a["end"]})
    season = int(getattr(s, "season_calendar_year", 0) or 0)
    for g in st["guys"]:
        mark(g["scout"]["id"], g["good"])
        p = got.get(g["id"])
        ours = bool(p) and str(p.get("team_id")) == _uid(s)
        if ours:
            st["loyal"][g["scout"]["id"]] = season + 1
        g["end"] = f"{g['scout']['name']} shouted for {g['name']}, and {'you took him' if ours else 'he ' + where(g['id'])}. It was a {'good' if g['good'] else 'bad'} call."
        if ours or g["good"]:
            lines.append({"kind": "scout", "good": g["good"], "text": g["end"]})
    for x in st["stories"]:
        x["end"] = f"{x['name']} {where(x['id'])}. {x['yes'] if x['true'] else x['no']}"
        lines.append({"kind": "story", "good": None if x["did"] in ("", "leave") else (x["answer"] == "yes") == x["true"], "text": x["end"]})
    for t in st["tips"]:
        if t["did"] != "check":
            x = st["sources"][t["from"]]
            x["all"] += 1
            x["right"] += int(t["real"])
        t["end"] = f"{t['from']} was {'right' if t['real'] else 'wrong'} about {t['name']}, who {where(t['id'])}."
        if t["real"]:
            lines.append({"kind": "tip", "good": t["did"] == "check", "text": t["end"]})
    if st["mocks"] and done:
        first = {int(p["overall_pick"]): p for p in done if int(p.get("overall_pick") or 0) <= 32}
        rows = st["mocks"][-1]["rows"]
        hit = sum(str((first.get(x["no"]) or {}).get("prospect_id")) == x["id"] for x in rows)
        inn = sum(any(str(p.get("prospect_id")) == x["id"] for p in first.values()) for x in rows)
        lines.append({"kind": "mock", "good": None, "text": f"{WRITER} put {hit} of 32 men at the right pick, and named {inn} of the 32 first-rounders."})
    lines.sort(key=lambda x: x["good"] is None)       # what you had a hand in comes first
    st["last"] = {"year": st["year"], "lines": lines}


def _club(n: Any) -> str:
    from services.exit_meetings import _last as last

    n = str(n or "")
    return next((x for x in ("Maple Leafs", "Red Wings", "Blue Jackets", "Golden Knights") if n.endswith(x)), last(n))


# ------------------------------------------------------------------ the plan
def _chance(rank: int, pick: int) -> float:
    """That a man ranked here is still there at this pick."""
    return 1.0 / (1.0 + math.exp((pick - rank) / (1.2 + 0.13 * pick)))


def plan_rows(s: Any, st: Dict[str, Any]) -> List[Dict[str, Any]]:
    from services.franchise_entry_draft import calculate_team_needs

    F, key = _F(), st["plan"] or "best"
    P = F.get_scouting_prospects(s)["prospects"]
    picks = [x for x in F._owned_picks(s, _year(s)) if x["round"] <= 4][:5]
    want = {"Center Depth": "C", "Wing Depth": "W", "Right-Shot Defense": "D", "Goalie Pipeline": "G"}
    needs = [want[x["category"]] for x in calculate_team_needs(s, _uid(s)) if x["category"] in want] or [_thin(s)]
    word = {"C": "centre", "W": "winger", "D": "defenceman", "G": "goalie"}
    tier = {"Low": 0, "Medium": 1, "Moderate": 1, "High": 2, "Extreme": 3}
    gone = {str(x) for x in (getattr(s, "draft_state", None) or {}).get("drafted_prospect_ids") or []} if not getattr(s, "draft_completed", False) else set()
    rows = []
    for p in P[:330]:
        if p.get("do_not_draft") or str(p["id"]) in gone:
            continue
        up, fl = p.get("upside_range") or {}, p.get("ovr_range") or {}
        pos = str(p.get("position") or "")
        grp = "W" if pos in ("LW", "RW", "W") else pos if pos in ("C", "D", "G") else "D"
        rows.append((p, (float(up.get("low") or 60) + float(up.get("high") or 80)) / 2, float(up.get("high") or 80), (float(fl.get("low") or 50) + float(fl.get("high") or 60)) / 2, grp, tier.get(str(p.get("risk")), 1)))
    out, used = [], set()
    for pk in picks:
        n = int(pk["overall"])

        def worth(r: Tuple) -> float:
            p, mid, hi, now, grp, risk = r
            v = -14.0 * math.log(int(p.get("rank") or 999) + 6) + 0.55 * mid + 0.15 * now + (5.0 if p.get("target") else 2.0 if p.get("watchlist") else 0)
            if key == "need":
                v += 7.0 if grp in needs else 0
            elif key == "swing":
                v += 0.7 * hi + 0.25 * mid
            elif key == "safe":
                v += 0.6 * now - 9.0 * risk
            return v

        men = []
        for lab, lo, hi_, title in (("there", 0.55, 0.9, "Should be there"), ("fall", 0.12, 0.42, "Might fall to you"), ("safe", 0.9, 0.995, "Still there if all else fails")):
            c = [r for r in rows if lo <= _chance(int(r[0].get("rank") or 999), n) < hi_ and str(r[0]["id"]) not in used]
            if not c:
                continue
            r = max(c, key=worth)
            p, mid, hi, now, grp, risk = r
            used.add(str(p["id"]))
            why = [f"You are short of a {word[grp]}." if grp in needs else "", "You marked him as a target." if p.get("target") else "",
                   "Low risk." if risk == 0 else "High risk." if risk >= 2 else ""]
            pct = float(p.get("scouted_percentage") or 0)
            men.append({"id": str(p["id"]), "name": p["name"], "pos": pos_of(p), "rank": p.get("rank"), "club": p.get("team"), "league": p.get("league"), "kind": lab, "title": title,
                        "chance": round(100 * _chance(int(p.get("rank") or 999), n)), "why": " ".join(w for w in why if w) or "The best value left on the board.", "file": round(pct), "starred": bool(p.get("watchlist")),
                        "ovr": [round(x) for x in ((p.get("ovr_range") or {}).get("low") or 0, (p.get("ovr_range") or {}).get("high") or 0)], "pot": [round(x) for x in ((p.get("upside_range") or {}).get("low") or 0, (p.get("upside_range") or {}).get("high") or 0)]})
        out.append({"overall": n, "round": pk["round"], "via": pk.get("via"), "guess": bool(pk.get("estimated")), "men": men})
    return out


def _thin(s: Any) -> str:
    """The position with the fewest young men coming, for its size."""
    t, n = _teams(s).get(_uid(s)), {"C": 0, "W": 0, "D": 0, "G": 0}
    from services.franchise_entry_draft import _pos_code

    seen = set()
    for lst in ("roster", "ahl_roster", "prospect_pool", "prospects"):
        for p in getattr(t, lst, None) or []:
            if id(p) in seen or int(getattr(getattr(p, "identity", None), "age", 0) or getattr(p, "age", 0) or 30) > 24:
                continue
            seen.add(id(p))
            c = _pos_code(p)
            n["W" if c in ("LW", "RW", "W") else c if c in n else "D"] += 1
    return min(n, key=lambda k: n[k] / {"C": 4, "W": 8, "D": 6, "G": 1.5}[k])


def pos_of(p: Dict[str, Any]) -> str:
    return str(p.get("position") or "")


def _next(s: Any, st: Dict[str, Any], plan: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The three most useful things to do today, most urgent first."""
    out: List[Dict[str, Any]] = []
    if not st["plan"]:
        out.append({"do": "plan", "head": "Choose how you want to draft", "why": "It decides which names you see below."})
    for a in st["args"]:
        if not a["did"]:
            out.append({"do": "args", "head": f"Settle the argument about {a['name']}", "why": f"{a['yes']['name']} loves him. {a['no']['name']} does not."})
    for x in st["stories"]:
        if not x["did"]:
            out.append({"do": "stories", "head": f"Find out about {x['name']}", "why": f"{x['q']} {'The whole league is asking.' if x['out'] else 'Only you have heard about it.'}"})
    for t in st["tips"]:
        if not t["did"]:
            out.append({"do": "tips", "head": f"Somebody tipped you about {t['name']}", "why": f"{t['from']} {t['job']}."})
    for pk in plan[:2]:
        for m in pk["men"]:
            if m["file"] < 45 and len(out) < 6:
                out.append({"do": "scout", "id": m["id"], "head": f"Send a scout to {m['name']}", "why": f"He could be your man at #{pk['overall']}, and you hardly know him.", "cost": _look_price(s, m["id"])})
    return out[:3]


def _look_price(s: Any, pid: str) -> int:
    F = _F()
    st = F._ensure_scouting_state(s)
    e = next((x for x in _entries(s) if str(x.get("key")) == pid), None)
    done = int(((F._prospect_overlay(st, pid).get("topics") or {}).get("potential") or {}).get("looks") or 0)
    return int(F._topic_cost(s, st, e, "potential", min(done, F.TOPIC_LOOKS - 1))) if e else 0


# ------------------------------------------------------------------ the desk
def waiting(s: Any) -> List[Dict[str, Any]]:
    st = getattr(s, "war_room", None)
    if not isinstance(st, dict) or st.get("year") != _year(s) or getattr(s, "draft_completed", False):
        return []
    return [{"kind": k, "name": x["name"]} for k, key in (("argument", "args"), ("story", "stories"), ("tip", "tips")) for x in st[key] if not x["did"]]


_HIDE = ("good", "true", "lie", "real", "by", "eye")


def payload(s: Any) -> Dict[str, Any]:
    st = state(s)
    if not st["done"]:
        tick(s)
    over = bool(getattr(s, "draft_completed", False))
    clean = lambda rows: [{k: v for k, v in x.items() if k not in _HIDE} for x in rows]
    try:
        plan = [] if over else plan_rows(s, st)
    except Exception:
        _log.exception("draft plan failed")
        plan = []
    _, left = _money(s)
    F = _F()
    rec = []
    for sc in _scouts(s):
        r = st["record"].get(str(sc["id"])) or [0, 0]
        rec.append({**_who(s, sc), "region": sc.get("region"), "right": r[0], "all": r[1], "loyal": speed(s, sc["id"]) > 1})
    ranks = {str(e["key"]): _rank(e) for e in _entries(s)}
    for x in [*st["args"], *st["guys"], *st["stories"], *st["tips"]]:
        x["rank"] = ranks.get(x["id"], x["rank"])
    return {"year": st["year"], "over": over, "left": round(left), "plans": [{"key": k, "name": a, "text": b, "on": st["plan"] == k} for k, (a, b) in PLANS.items()], "plan": plan,
            "next": [] if over else _next(s, st, plan), "args": clean(st["args"]), "guys": clean(st["guys"]), "stories": clean(st["stories"]),
            "tips": [{**x, "from_right": st["sources"][x["from"]]["right"], "from_all": st["sources"][x["from"]]["all"]} for x in clean(st["tips"])],
            "mock": st["mocks"][-1] if st["mocks"] else None, "writer": WRITER, "log": st["log"][:6], "record": rec, "last": st["last"], "waiting": len(waiting(s)),
            "cost": {"look": LOOK, "both": BOTH, "tip": TIP}, "days": {"look": LOOK_DAYS, "ask": ASK_DAYS, "both": BOTH_DAYS, "tip": TIP_DAYS_OUT}}


def act(s: Any, body: Dict[str, Any]) -> Dict[str, Any]:
    st, what, pid, day = state(s), str(body.get("what") or ""), str(body.get("id") or ""), _day(s)
    if getattr(s, "draft_completed", False):
        raise ValueError("The draft is over. The next class comes with the new season.")
    if what == "plan":
        if body.get("key") not in PLANS:
            raise ValueError("Pick one of the four plans.")
        st["plan"] = str(body["key"])
        return {"ok": True, "message": f"Your plan: {PLANS[st['plan']][0].lower()}."}
    if what == "star":
        F = _F()
        fs = F._ensure_scouting_state(s)
        on = not F._prospect_overlay(fs, pid).get("watchlist")
        _overlay(s, pid, watchlist=on)
        return {"ok": True, "message": "On your shortlist." if on else "Off your shortlist."}
    if what == "scout":
        r = _F().scout_topic(s, pid, "potential")
        if not r.get("ok"):
            raise ValueError(r.get("message") or "Your scouts could not go.")
        return {"ok": True, "message": r["message"]}
    if what == "arg":
        a = next((x for x in st["args"] if x["id"] == pid), None)
        key = str(body.get("key") or "")
        if a is None or a["did"] or key not in ("yes", "no", "both"):
            raise ValueError("That argument is settled.")
        if key == "both":
            _pay(s, f"Two scouts back to {a['name']}", BOTH)
            a.update(did=key, back=day + BOTH_DAYS)
            if _off(s):
                _both_back(s, a)
            return {"ok": True, "message": f"Both are on their way to see {_last(a['name'])} again."}
        a["did"] = key
        if key == "yes":
            _overlay(s, pid, 6.0, f"You backed {a['yes']['name']} on him.", target=True, watchlist=True, do_not_draft=False)
        else:
            _overlay(s, pid, 6.0, f"You backed {a['no']['name']}, who would not take him.", target=False)
        return {"ok": True, "message": f"You backed {a[key]['name']}. The draft will show who was right."}
    if what == "story":
        x = next((y for y in st["stories"] if y["id"] == pid), None)
        key = str(body.get("key") or "")
        if x is None or x["did"] not in ("", "ask") or key not in ("look", "ask", "leave") or (x["did"] == "ask" and key != "look"):
            raise ValueError("You already dealt with that.")
        if key == "look":
            _pay(s, f"Finding out about {x['name']}", LOOK)
            x.update(did=key, back=day + LOOK_DAYS, answer="")
        elif key == "ask":
            x.update(did=key, back=day + ASK_DAYS)
        else:
            x["did"] = key
        if key != "leave" and _off(s):
            _story_back(s, x)
        return {"ok": True, "message": {"look": "Your people are asking around.", "ask": "You called him. He will call back.", "leave": "You left it alone."}[key]}
    if what == "tip":
        t = next((y for y in st["tips"] if y["id"] == pid), None)
        key = str(body.get("key") or "")
        if t is None or t["did"] or key not in ("check", "leave"):
            raise ValueError("You already answered that tip.")
        if key == "check":
            _pay(s, f"Checking the tip about {t['name']}", TIP)
            t.update(did=key, back=day + TIP_DAYS_OUT)
            if _off(s):
                _tip_back(s, st, t)
        else:
            t["did"] = key
        return {"ok": True, "message": f"A scout goes to see {_last(t['name'])}." if key == "check" else "You let it go."}
    raise ValueError("Unknown war room action.")
