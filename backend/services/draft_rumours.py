"""Draft rumours: lie about a prospect before the draft, and find out which rumours about others are lies.

Yours: three a draft. "doubt" makes the clubs that believe it mark him down, so he falls towards you. "hype" makes them
want him, so somebody spends a high pick on him and another man falls. Said quietly fewer clubs hear it; told to a
reporter more do, but you are found out more often. Found out means everybody learns the opposite: they know you want
him, they mark him up, they trust you less next time, and a man you talked down never forgets it.
Theirs: four a season about prospects near the top. Some are true (his ceiling really is low for his place on the
list), some are lies by a club that wants him. You can have two of them checked.

Units on a club's draft board are log ranks: -0.45 is a man rated 8th going about 13th.

State: ``session.rumours`` = {"season", "mine": [...], "theirs": [...], "checks", "trust", "old"}.
"""
from __future__ import annotations

import logging
import random
from typing import Any, Dict, List, Optional

_log = logging.getLogger(__name__)

MAX, CHECKS = 3, 2
DOWN, UP, FOUND = -0.45, 0.40, 0.30
WAYS = {"quiet": (0.32, 0.08, "A quiet word to a few scouts"), "press": (0.60, 0.24, "A story for a reporter")}
KINDS = {"doubt": "Talk him down", "hype": "Talk him up"}
DOUBTS = ("has a bad knee", "fights with his coach", "hardly trained last summer", "hides a shoulder injury", "is lazy in practice")
LATE = 3                    # days until you hear that you were found out
GRUDGE = -9.0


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
    return random.Random("|".join(map(str, (getattr(s, "session_id", ""), "rumour", *salt))))


def _drafting(s: Any) -> bool:
    st = getattr(s, "draft_state", None) or {}
    return bool(st.get("draft_started")) and int(st.get("draft_year") or 0) == _season(s) + 1


def state(s: Any) -> Dict[str, Any]:
    st = getattr(s, "rumours", None)
    if not isinstance(st, dict):
        st = s.rumours = {"season": _season(s), "mine": [], "theirs": [], "checks": CHECKS, "trust": 70.0, "old": []}
    if st["season"] != _season(s):
        _close(s, st)
    return st


_LAST: Dict[str, Any] = {}      # the board of one save on one day: it costs two seconds to build


def _board(s: Any) -> List[Dict[str, Any]]:
    from services.franchise_sim import build_draft_class_rankings

    b = getattr(s, "_cached_draft_class_rankings", None)
    if not isinstance(b, dict) or not b.get("entries"):
        key = (id(s), str(getattr(s, "session_id", "")), _season(s), _day(s), str(getattr(s, "phase", "")))
        if _LAST.get("key") != key:
            b = build_draft_class_rankings(s, s.sim)
            _LAST.update(key=key, board=b)
        b = _LAST["board"]
    return b.get("entries") or []


def _player(s: Any, pid: str) -> Any:
    from services.hockey_schools import _find

    got = _find(s).get(pid)
    return got[0] if got else None


# ------------------------------------------------------------------ what the clubs do with it
def believers(s: Any, r: Dict[str, Any]) -> List[str]:
    return r["believe"]


def shift(s: Any, team_id: Any, pid: Any) -> float:
    """Read for every prospect on every computer club's board."""
    st = getattr(s, "rumours", None)
    if not isinstance(st, dict) or not st["mine"] or st["season"] != _season(s):
        return 0.0
    out = 0.0
    for r in st["mine"]:
        if r["id"] != str(pid):
            continue
        if r["found"]:
            out += FOUND if r["kind"] == "doubt" else -FOUND * 0.5
        elif str(team_id) in r["believe"]:
            out += DOWN if r["kind"] == "doubt" else UP
    return out


def pull(player: Any, team: Any) -> tuple:
    """Read by player_destination_factors: he knows who lied about him."""
    tid = str(getattr(team, "team_id", "") or getattr(team, "id", "") or "")
    return ("You spread lies about him before his draft", GRUDGE) if tid and getattr(player, "_smeared_by", None) == tid else ("", 0.0)


# ------------------------------------------------------------------ the calendar
def tick(s: Any) -> None:
    if _uid(s) not in _teams(s):
        return
    st = state(s)
    for r in st["mine"]:
        if r["leak"] and not r["found"] and (_day(s) >= r["day"] + LATE or str(getattr(s, "phase", "")) not in ("regular", "preseason")):
            r["found"] = True
            st["trust"] = max(10.0, st["trust"] - 25.0)
            p = _player(s, r["id"])
            if p is not None and r["kind"] == "doubt":
                p._smeared_by = _uid(s)
            _pop(s, f"found:{r['id']}", "You were found out", f"The other clubs know you made up the story about {r['name']}. {'Now they know you want him, and they rate him higher.' if r['kind'] == 'doubt' else 'Nobody believes your praise.'} They will trust you less.", False)
    if str(getattr(s, "phase", "")) == "regular" and _day(s) >= 60 and not st["theirs"]:
        _their_rumours(s, st)


def _their_rumours(s: Any, st: Dict[str, Any]) -> None:
    from services.hockey_schools import _find, _pot

    top = _board(s)[4:70]
    at, rows = _find(s), []
    for e in top:
        got = at.get(str(e.get("key") or ""))
        if got:
            rows.append((int(e.get("rank") or 999), _pot(got[0]), e, got[0]))
    if len(rows) < 12:
        return
    rng = _rng(s, "theirs", _season(s))
    # Below or above what a man in his place usually has.
    slope = sorted((pot - (93.0 - 0.13 * rank), i) for i, (rank, pot, _, _) in enumerate(rows))
    k = len(slope) // 3
    n_true = rng.choice((1, 2, 2, 3))
    picks = [(i, True) for _, i in rng.sample(slope[:k], n_true)] + [(i, False) for _, i in rng.sample(slope[-k:], 4 - n_true)]
    rng.shuffle(picks)
    clubs = [t for t in sorted(_teams(s)) if t != _uid(s)]
    for i, true in picks:
        rank, _, e, p = rows[i]
        st["theirs"].append({"id": str(p.id), "name": _ce()._player_name(p), "pos": _ce()._player_pos(p), "rank": rank, "what": rng.choice(DOUBTS), "true": true, "from": "" if true else rng.choice(clubs), "known": False})
    _pop(s, "theirs", "Four rumours about the draft", "Scouts hear bad things about four top prospects. Some of it is true. Some of it comes from clubs that want them. You can have two checked.", True)


def _close(s: Any, st: Dict[str, Any]) -> None:
    """A new season: write down what the rumours did."""
    rows = []
    for r in st["mine"]:
        p = _player(s, r["id"])
        n = int(getattr(p, "draft_overall_pick", 0) or 0) if p is not None else 0
        tid = str(getattr(p, "nhl_rights_team_id", "") or "") if p is not None else ""
        rows.append({"season": st["season"], "name": r["name"], "kind": r["kind"], "rank": r["rank"], "pick": n, "club": getattr(_teams(s).get(tid), "name", ""), "mine": tid == _uid(s), "found": r["found"], "believed": 0 if r["found"] else len(r["believe"])})
    st["old"] = [*rows, *st["old"]][:15]
    # A lie that worked is still seen through in the end; quiet years mend a name.
    st["trust"] = max(10.0, min(90.0, st["trust"] - 6.0 * sum(not r["found"] for r in st["mine"]) + (10.0 if not st["mine"] else 4.0)))
    st.update({"season": _season(s), "mine": [], "theirs": [], "checks": CHECKS})


def _pop(s: Any, key: str, headline: str, body: str, good: bool) -> None:
    try:
        from services.user_season_alerts import _popup

        _popup(s, f"rumour:{_season(s)}:{key}", {"headline": headline, "summary": body, "body": body, "source_label": "Draft rumours", "theme": "success" if good else "warning", "event_type": "rumour",
                                                 "actions": [{"id": "open_rumour", "label": "Open Draft rumours"}]})
    except Exception:
        _log.debug("rumour popup failed", exc_info=True)


# ------------------------------------------------------------------ the desk
def _chance(st: Dict[str, Any], way: str) -> float:
    return min(0.85, WAYS[way][0] * (0.4 + st["trust"] / 115.0))


def payload(s: Any) -> Dict[str, Any]:
    st = state(s)
    n = max(1, len(_teams(s)) - 1)
    open_ = str(getattr(s, "phase", "")) in ("regular", "playoffs", "playoff_ready", "post_cup", "offseason") and not _drafting(s) and not getattr(s, "draft_completed", False)
    told = {r["id"] for r in st["mine"]}
    return {
        "open": open_, "left": MAX - len(st["mine"]), "max": MAX, "trust": round(st["trust"]), "checks": st["checks"], "clubs": n,
        "ways": [{"key": k, "name": v[2], "believe": round(n * _chance(st, k)), "found": round(100 * v[1])} for k, v in WAYS.items()],
        "names": [{"id": str(e.get("key")), "name": e.get("name"), "pos": e.get("position"), "rank": int(e.get("rank") or 0)} for e in _board(s)[:120] if str(e.get("key")) not in told] if open_ else [],
        "mine": [{k: r[k] for k in ("id", "name", "pos", "rank", "kind", "found")} | {"about": r["about"]} for r in st["mine"]],
        "theirs": [{k: r[k] for k in ("id", "name", "pos", "rank", "what", "known")} | ({"true": r["true"], "from": getattr(_teams(s).get(r["from"]), "name", "")} if r["known"] else {}) for r in st["theirs"]],
        "old": st["old"],
    }


def act(s: Any, body: Dict[str, Any]) -> Dict[str, Any]:
    st, do, pid = state(s), str(body.get("do") or ""), str(body.get("id") or "")
    if do == "check":
        r = next((r for r in st["theirs"] if r["id"] == pid), None)
        if r is None or r["known"]:
            raise ValueError("There is nothing to check.")
        if st["checks"] <= 0:
            raise ValueError("Your scouts have no time for another check.")
        st["checks"] -= 1
        r["known"] = True
        if r["true"]:
            return {"ok": True, "message": f"It is true. {r['name']} will not become as good as the list says."}
        return {"ok": True, "message": f"It is a lie by the {getattr(_teams(s).get(r['from']), 'name', '')}. {r['name']} is better than people say."}
    if do != "tell":
        raise ValueError("Unknown action.")
    kind, way = str(body.get("kind") or ""), str(body.get("way") or "")
    if kind not in KINDS or way not in WAYS:
        raise ValueError("Pick what you say and who you tell.")
    if _drafting(s) or getattr(s, "draft_completed", False):
        raise ValueError("The draft has started. It is too late for rumours.")
    if len(st["mine"]) >= MAX:
        raise ValueError(f"{MAX} rumours a draft is the most. More would be too obvious.")
    if any(r["id"] == pid for r in st["mine"]):
        raise ValueError("You already told a story about him.")
    e = next((e for e in _board(s) if str(e.get("key")) == pid), None)
    if e is None:
        raise ValueError("He is not in this draft.")
    rng = _rng(s, _season(s), pid, kind, way)
    p = _chance(st, way)
    clubs = [t for t in sorted(_teams(s)) if t != _uid(s)]
    r = {"id": pid, "name": e.get("name"), "pos": e.get("position"), "rank": int(e.get("rank") or 0), "kind": kind, "way": way, "day": _day(s), "found": False, "leak": rng.random() < WAYS[way][1],
         "believe": [t for t in clubs if rng.random() < p], "about": round(len(clubs) * p)}
    st["mine"].append(r)
    return {"ok": True, "message": f"The story about {r['name']} is out. About {r['about']} of {len(clubs)} clubs should believe it."}
