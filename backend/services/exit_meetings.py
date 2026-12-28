"""Locker clean-out day: the season is over, and the men who matter sit down with you one last time.

Up to six meetings, each about something true in the save: a body that never healed, a man who cannot stand the coach, one
who wants more ice, a contract that runs out, a kid who asks what to work on, a captain who speaks for the room. You
answer each one. What you promise is checked next season. If the summer moves on without you, the assistant GM holds the
meetings and promises nothing.

State: ``session.exit_day`` {"season", "team_id", "men": [...], "due": [...], "log": [...]}.
"""
from __future__ import annotations

import logging
import random
import zlib
from typing import Any, Dict, List, Optional, Tuple

_log = logging.getLogger(__name__)

MOST = 6
CHECK = 20               # games of the new season before a promise about ice time is judged
OP_GAMES = 12            # what an operation in May costs in October
MORE = 1.0               # minutes a night he expects on top
WORK = {"shot": ("His shot", ("off_",)), "skate": ("His skating", ("skg_",)), "gym": ("His strength", ("phy_",)), "def": ("His defence", ("def_",))}


def _ce():
    from services import contract_economy

    return contract_economy


def _uid(s: Any) -> str:
    return str(getattr(s, "user_team_id", "") or "")


def _season(s: Any) -> int:
    return int(getattr(s, "season_calendar_year", 0) or 0)


def _teams(s: Any) -> Dict[str, Any]:
    return getattr(s, "team_by_id", None) or {}


def _name(p: Any) -> str:
    return str(getattr(getattr(p, "identity", None), "name", "") or "Player")


def _last(n: str) -> str:
    return n.split(" ")[-1]


def _age(p: Any) -> int:
    return int(getattr(getattr(p, "identity", None), "age", 0) or 27)


def _ovr(p: Any) -> float:
    return float(_ce()._player_ovr(p))


def _goalie(p: Any) -> bool:
    return str(_ce()._player_pos(p) or "").upper().startswith("G")


def _t(p: Any, k: str) -> float:
    return float(getattr(getattr(p, "traits", None), k, 0.5) or 0.5)


def _psy(p: Any, k: str, d: float = 0.6) -> float:
    v = getattr(getattr(p, "psych", None), k, None)
    return float(v) if v is not None else d


def _put(p: Any, k: str, d: float) -> None:
    ps = getattr(p, "psych", None)
    if ps is not None and hasattr(ps, k):
        setattr(ps, k, max(0.05, min(1.0, float(getattr(ps, k) or 0.5) + d)))


def _feel(p: Any, d: float) -> None:
    _put(p, "morale", d)


def _rng(s: Any, *k: Any) -> random.Random:
    return random.Random(zlib.crc32(f"{getattr(s, 'session_id', '')}|exit|{k}".encode()))


def _toi(s: Any, pid: str) -> Tuple[int, float]:
    r = (getattr(s, "player_season_stats", None) or {}).get(pid) or {}
    gp = int(r.get("gp") or r.get("games_played") or 0)
    mins = r.get("toi_per_gp") or r.get("toi_per_gp_min") or 0
    if not mins and gp:
        mins = float(r.get("toi_sec") or 0) / 60 / gp
    return gp, float(mins or 0)


def _stage(s: Any) -> str:
    return str(getattr(s, "offseason_stage", "") or "")


# ------------------------------------------------------------------ who comes in, and what is true
def _coach(s: Any) -> str:
    return str(getattr(s, "head_coach_name", "") or "the coach")


def _cast(s: Any) -> List[Dict[str, Any]]:
    t, sy = _teams(s).get(_uid(s)), _season(s)
    men = sorted((p for p in getattr(t, "roster", None) or [] if not getattr(p, "retired", False)), key=_ovr, reverse=True)
    rank = {str(p.id): i for i, p in enumerate(men)}
    toi = {str(p.id): _toi(s, str(p.id)) for p in men}
    used: set = set()
    out: List[Dict[str, Any]] = []

    def add(p: Any, kind: str, line: str, fact: str, choices: List[Dict[str, str]], **more: Any) -> None:
        used.add(str(p.id))
        out.append({"pid": str(p.id), "name": _name(p), "kind": kind, "line": line, "fact": fact, "choices": choices, "answer": None, "result": "", **more})

    def free(rows: List[Any]) -> List[Any]:
        return [p for p in rows if str(p.id) not in used]

    # his body
    hurt = [p for p in free(men[:20]) if isinstance(getattr(p, "_weak_spot", None), dict)]
    if hurt:
        p = hurt[0]
        part = str(p._weak_spot.get("part") or "knee")
        add(p, "body", f"I never told the press, but my {part} was bad all year. It still is.", f"His {part} is a weak spot. He gets hurt there more easily.", [
            {"key": "op", "label": "Have the operation", "does": f"Healed for good. He misses the first {OP_GAMES} games."},
            {"key": "gym", "label": "Fix it in the gym", "does": "An even chance that it heals. He starts on time."},
            {"key": "leave", "label": "Leave it", "does": "He starts on time, and it can go again."}], part=part)
    # the coach
    cold = sorted((p for p in free(men[:14]) if _psy(p, "coach_relationship") <= 0.42), key=lambda p: _psy(p, "coach_relationship"))
    if cold:
        p = cold[0]
        add(p, "coach", f"I'll be honest. I can't play for {_coach(s)} another year.", "He and the coach do not get along.", [
            {"key": "talk", "label": "I will talk to both of you", "does": "Two chances in three that it gets better. If not, he feels alone."},
            {"key": "stay", "label": "The coach stays, and so do you", "does": "He is unhappy, and he knows where he stands."},
            {"key": "home", "label": "I will find you another club", "does": "He is happy today. If he is still here when the season starts, he never trusts you again."}])
    # ice time: he plays less than his level says
    def owed(p: Any) -> float:
        gp, m = toi[str(p.id)]
        same = [toi[str(x.id)][1] for x in men if not _goalie(x) and (str(_ce()._player_pos(x)).upper().startswith(("D", "LD", "RD"))) == (str(_ce()._player_pos(p)).upper().startswith(("D", "LD", "RD"))) and toi[str(x.id)][0] >= 30]
        if gp < 30 or len(same) < 5:
            return 0.0
        better = sum(1 for x in men if x is not p and not _goalie(x) and (str(_ce()._player_pos(x)).upper().startswith(("D", "LD", "RD"))) == (str(_ce()._player_pos(p)).upper().startswith(("D", "LD", "RD"))) and _ovr(x) > _ovr(p) and toi[str(x.id)][0] >= 30)
        return sorted(same, reverse=True)[min(better, len(same) - 1)] - m
    want = sorted((p for p in free(men[:20]) if not _goalie(p) and owed(p) >= 1.2), key=lambda p: -owed(p) * (0.6 + _t(p, "ego")))
    if want:
        p = want[0]
        m = round(toi[str(p.id)][1], 1)
        add(p, "ice", f"{m} minutes a night. I'm better than that, and you know it.", f"Men of his level on your club played about {round(owed(p), 1)} minutes more.", [
            {"key": "yes", "label": "You will play more", "does": f"He is happy now. After {CHECK} games he must be up by a minute, or he feels lied to."},
            {"key": "camp", "label": "Win it in camp", "does": "Fighters like that answer. Others do not." },
            {"key": "no", "label": "This is your role", "does": "He is unhappy, but nothing hangs over next season."}], toi=m)
    # his contract
    exp = [p for p in free(men[:16]) if _ce()._contract_expiry_year(p) in (sy + 1, sy + 2)]
    exp.sort(key=lambda p: (_ce()._contract_expiry_year(p), rank[str(p.id)]))
    if exp:
        p = exp[0]
        now = _ce()._contract_expiry_year(p) == sy + 1
        likes = 0.5 * _psy(p, "morale") + 0.3 * _t(p, "loyalty") + 0.2 * _psy(p, "coach_relationship")
        line = "My contract is up. I want to stay here." if likes >= 0.6 else "My contract is up. I will listen to everybody." if likes >= 0.42 else "My contract is up. I think I'm done here."
        if not now:
            line = line.replace("My contract is up.", "I have one more year on my contract.")
        add(p, "deal", line, f"His contract runs out {'this summer' if now else 'next summer'}.", [
            {"key": "want", "label": "You are part of the plan", "does": "He asks for 4% less from you. Let him walk, and the room remembers it."},
            {"key": "wait", "label": "We will see what the market says", "does": "Nothing changes."},
            {"key": "out", "label": "We are going another way", "does": "He is hurt, but he can plan. His friends in the room respect the honesty."}])
    # a kid
    kids = [p for p in free(men + list(getattr(t, "ahl_roster", None) or [])) if _age(p) <= 23 and not _goalie(p)]
    if kids:
        p = max(kids, key=lambda x: _ovr(x) + 2 * (23 - _age(x)))
        odds = _odds(p)
        add(p, "kid", "Tell me what to work on, and I will do it every day until camp.", f"He is {_age(p)}. {'He works harder than most.' if odds >= 65 else 'He does not always finish what he starts.' if odds <= 45 else 'He is a normal worker.'}",
            [{"key": k, "label": v[0], "does": f"{odds}% that you see it at camp."} for k, v in WORK.items()], odds=odds)
    # the voice of the room
    voice = sorted(free([p for p in men if _age(p) >= 25]), key=lambda p: (str(p.id) != _captain(s), -_t(p, "leadership")))
    bad = _hated_rule(s, men)
    if voice and bad:
        p = voice[0]
        add(p, "room", f"The boys asked me to say it. Nobody can stand \"{bad[1]}\".", f"{bad[2]} of your men hate that house rule.", [
            {"key": "drop", "label": "It is gone", "does": "The room is happier. The rules count for a little less."},
            {"key": "keep", "label": "The rule stays", "does": "They grumble, and take the rules more seriously."}], rule=bad[0])
    return out[:MOST]


def _odds(p: Any) -> int:
    return int(max(25, min(85, round(20 + 45 * _t(p, "work_ethic") + 25 * _t(p, "coachability")))))


def _captain(s: Any) -> str:
    t = _teams(s).get(_uid(s))
    return str(getattr(t, "captain_id", "") or getattr(s, "captain_id", "") or "")


def _hated_rule(s: Any, men: List[Any]) -> Optional[Tuple[str, str, int]]:
    try:
        from services import house_rules as h

        rows = [(k, h.RULES[k][0], sum(1 for p in men if h.view(p, k) < 0)) for k in h.state(s)["clubs"].get(_uid(s)) or []]
        top = max(rows, key=lambda r: r[2], default=None)
        return top if top and top[2] >= 6 else None
    except Exception:
        _log.debug("house rules unread", exc_info=True)
        return None


def _find(s: Any, pid: str) -> Tuple[Any, str, str]:
    for tid, t in _teams(s).items():
        for lvl in ("roster", "ahl_roster", "prospect_pool"):
            for p in getattr(t, lvl, None) or []:
                if str(p.id) == pid:
                    return p, tid, lvl
    return None, "", ""


# ------------------------------------------------------------------ the day itself
def begin(s: Any) -> None:
    sy = _season(s)
    old = getattr(s, "exit_day", None) or {}
    if old.get("season") == sy:
        return
    men = _cast(s)
    s.exit_day = {"season": sy, "team_id": _uid(s), "men": men, "due": [d for d in old.get("due") or [] if d.get("season", 0) > sy], "log": old.get("log") or [], "camp": old.get("camp")}
    if men:
        _pop(s, f"day:{sy}", "Locker clean-out day", f"The season is over. {len(men)} of your men want to talk before they go home.", "Sit down with them", "info")


def _pop(s: Any, key: str, head: str, body: str, button: str, tone: str, **more: Any) -> None:
    try:
        from services.user_season_alerts import _popup

        _popup(s, f"exit:{key}", {"headline": head, "summary": body, "body": body, "source_label": "Exit meetings", "theme": tone, "event_type": "exit_day",
                                  "summer": str(getattr(s, "phase", "")) not in ("regular", "preseason", "playoffs"),
                                  "actions": [{"id": "open_exit", "label": button, "primary": True}], **more})
    except Exception:
        _log.debug("exit popup failed", exc_info=True)


def _answer(s: Any, m: Dict[str, Any], key: str, staff: bool = False) -> str:
    p, tid, _ = _find(s, m["pid"])
    st, sy = s.exit_day, _season(s)
    name, last = m["name"], _last(m["name"])
    m["answer"], m["staff"] = key, staff
    if p is None or tid != _uid(s):
        m["result"] = f"{last} is no longer with your club."
        return m["result"]
    r, kind, say = _rng(s, sy, m["pid"]), m["kind"], ""
    due = {"season": sy + 1, "pid": m["pid"], "name": name, "kind": kind, "key": key}
    if kind == "body":
        if key == "op":
            p._weak_spot = None
            st["due"].append(due)
            say = f"The operation went well. {last} is back about {OP_GAMES} games into the season."
        elif key == "gym":
            due["ok"] = r.random() < 0.5
            st["due"].append({**due, "part": m["part"]})
            say = f"{last} starts on Monday. You will know at camp."
        else:
            say = f"{last} shrugs. The {m['part']} stays a risk."
    elif kind == "coach":
        if key == "talk":
            ok = r.random() < 2 / 3
            _put(p, "coach_relationship", 0.3 if ok else -0.05)
            _feel(p, 0.05 if ok else -0.10)
            say = f"They talked for two hours. {last} will give it another go." if ok else f"They talked for two hours, and it got worse. {last} feels alone with this."
        elif key == "stay":
            _feel(p, -0.07)
            say = f"{last} nods and leaves. Not happy, but no surprises."
        else:
            _feel(p, 0.10)
            st["due"].append(due)
            say = f"{last} thanks you. Trade him before the season starts."
    elif kind == "ice":
        if key == "yes":
            _feel(p, 0.08)
            st["due"].append({**due, "toi": m["toi"]})
            say = f"{last} smiles for the first time in weeks. He will count the minutes."
        elif key == "camp":
            up = _t(p, "competitiveness") >= 0.5
            _feel(p, 0.05 if up else -0.05)
            say = f"\"Fine. I will.\" {last} likes the challenge." if up else f"{last} heard a no."
        else:
            _feel(p, -0.07)
            say = f"{last} knows where he stands."
    elif kind == "deal":
        if key == "want":
            _feel(p, 0.05)
            from services.negotiation_meetings import _contract_expiry

            p._exit_ask_shift = {"team_id": _uid(s), "expiry": _contract_expiry(p), "pct": -4.0}
            st["due"].append({**due, "expiry": _contract_expiry(p), "season": _ce()._contract_expiry_year(p)})
            say = f"{last} will call his agent. Now get it done."
        elif key == "wait":
            say = f"{last} says he understands. He expected that."
        else:
            _feel(p, -0.10)
            for x in getattr(_teams(s)[tid], "roster", None) or []:
                if x is not p and str(x.id) in (getattr(p, "_pals", None) or {}):
                    _feel(x, 0.03)
            say = f"{last} shakes your hand. He starts packing."
    elif kind == "kid":
        due["ok"] = r.random() * 100 < m["odds"]
        st["due"].append(due)
        _feel(p, 0.03)
        say = f"{last} writes it down. {WORK[key][0]}, all summer. You will see at camp."
    elif kind == "room":
        from services import house_rules as h

        hr = h.state(s)
        if key == "drop":
            hr["clubs"][_uid(s)] = [k for k in hr["clubs"][_uid(s)] if k != m["rule"]]
            hr["respect"] = max(0, hr["respect"] - 5)
            h._stamp(s, hr)
            say = "You take the sign off the wall in front of him."
        else:
            hr["respect"] = min(100, hr["respect"] + 5)
            say = f"{last} will tell them. They will live."
        for x in getattr(_teams(s)[tid], "roster", None) or []:
            if h.view(x, m["rule"]) < 0:
                _feel(x, 0.04 if key == "drop" else -0.02)
    m["result"] = say
    return say


STAFF = {"body": "leave", "coach": "stay", "ice": "no", "deal": "wait", "kid": None, "room": "keep"}


def on_stage(s: Any, stage: str) -> None:
    """The offseason moves: the day opens with the awards, and closes when the development report is written."""
    if stage == "awards":
        begin(s)
    elif stage == "draft_lottery":
        for m in (getattr(s, "exit_day", None) or {}).get("men") or []:
            if m["answer"] is None:
                _answer(s, m, STAFF[m["kind"]] or list(WORK)[zlib.crc32(m["pid"].encode()) % len(WORK)], staff=True)


# ------------------------------------------------------------------ next season
def tick(s: Any) -> None:
    st = getattr(s, "exit_day", None)
    if not isinstance(st, dict) or not st.get("due") or str(getattr(s, "phase", "")) not in ("preseason", "regular"):
        return
    keep, camp = [], []
    for d in st["due"]:
        if d["season"] > _season(s):
            keep.append(d)
            continue
        try:
            done = _judge(s, d)
        except Exception:
            _log.exception("exit meeting promise could not be judged")
            continue
        if done is None:
            keep.append(d)
        elif done:
            row = {"season": d["season"], "pid": d["pid"], "name": d["name"], "ok": done[0], "text": done[1]}
            st["log"] = (st["log"] + [row])[-30:]
            camp.append(row)
    st["due"] = keep
    if camp:
        good = sum(1 for c in camp if c["ok"])
        _pop(s, f"camp:{_season(s)}:{getattr(s, 'calendar_cursor', 0)}", camp[0]["text"].split(". ")[0] if len(camp) == 1 else "What became of the talks last spring",
             " ".join(c["text"] for c in camp), "See all of it", "positive" if good * 2 >= len(camp) else "warning", **({"player_id": camp[0]["pid"], "player_name": camp[0]["name"]} if len(camp) == 1 else {}))


def _judge(s: Any, d: Dict[str, Any]) -> Any:
    """None = too early, () = nothing to say, (good, text) = settled."""
    p, tid, lvl = _find(s, d["pid"])
    mine, last, reg = tid == _uid(s), _last(d["name"]), str(getattr(s, "phase", "")) == "regular"
    if d["kind"] == "deal":
        if p is not None and mine and _ce()._contract_expiry_year(p) > int(d.get("expiry") or 0):
            return True, f"{last} signed, as you both wanted."
        for x in getattr(_teams(s).get(_uid(s)), "roster", None) or []:
            if str(x.id) in (getattr(p, "_pals", None) or {}):
                _feel(x, -0.06)
        return False, f"You told {last} he was part of the plan, and he is gone. His friends in the room remember it."
    if d["kind"] == "coach":
        if not mine:
            return True, f"You found {last} another club, as you promised."
        if not reg:
            return None
        _feel(p, -0.30)
        return False, f"You promised {last} another club, and he is still here. He does not believe you any more."
    if p is None or not mine:
        return ()
    if d["kind"] == "body":
        if d["key"] == "op":
            from app.sim_engine.world import injuries as inj

            if not reg:
                return None
            if inj.injury_games_remaining(p) <= 0:
                inj.force_injury(p, "moderate", OP_GAMES, source="exit_day", label="Recovering from surgery")
            return True, f"{last} is healed for good, and back in about {OP_GAMES} games."
        if d["ok"]:
            p._weak_spot = None
            return True, f"{last} fixed his {d['part']} in the gym."
        return False, f"{last} worked all summer, and his {d['part']} is still a risk."
    if d["kind"] == "kid":
        what = WORK[d["key"]][0].lower().replace("his ", "")
        if not d["ok"]:
            return False, f"{last} came to camp, and his {what} looks the same as in April."
        from app.sim_engine.franchise.meeting_plans import raise_ratings

        got = raise_ratings(p, WORK[d["key"]][1], 0.6)
        return True, f"{last} did the work. His {what} is clearly better." + (f" Overall +{got:.1f}." if got >= 0.05 else "")
    if d["kind"] == "ice":
        gp, now = _toi(s, d["pid"])
        if not reg or gp < CHECK:  # in camp the minutes on file are still last year's
            return None
        if now >= d["toi"] + MORE:
            _feel(p, 0.05)
            return True, f"{last} plays {now:.1f} minutes a night now. You kept your word."
        _feel(p, -0.18)
        return False, f"You promised {last} more ice. He plays {now:.1f} minutes, after {d['toi']:.1f} last year. He feels lied to."
    return ()


def act(s: Any, body: Dict[str, Any]) -> Dict[str, Any]:
    st = getattr(s, "exit_day", None) or {}
    m = next((x for x in st.get("men") or [] if x["pid"] == str(body.get("pid") or "") and x["answer"] is None), None)
    if m is None or not open_now(s) or body.get("what") not in [c["key"] for c in m["choices"]]:
        return {"ok": False, "message": "That meeting is over."}
    return {"ok": True, "message": _answer(s, m, body["what"])}


def open_now(s: Any) -> bool:
    st = getattr(s, "exit_day", None) or {}
    return st.get("season") == _season(s) and st.get("team_id") == _uid(s) and str(getattr(s, "phase", "")) == "offseason" and _stage(s) in ("awards", "retirements", "board_of_governors", "salary_cap", "development_report")


def waiting(s: Any) -> int:
    return sum(1 for m in (getattr(s, "exit_day", None) or {}).get("men") or [] if m["answer"] is None) if open_now(s) else 0


def payload(s: Any) -> Dict[str, Any]:
    from services.trade_trees import _face

    st = getattr(s, "exit_day", None) or {}
    men = []
    for m in st.get("men") or []:
        p = _find(s, m["pid"])[0]
        men.append({**m, **(_face(p) if p is not None else {}), "age": _age(p) if p is not None else None, "ovr": round(_ovr(p)) if p is not None else None, "pos": str(_ce()._player_pos(p) or "") if p is not None else ""})
    return {"open": open_now(s), "season": st.get("season"), "men": men, "due": [{"name": d["name"], "kind": d["kind"], "key": d["key"]} for d in st.get("due") or []], "log": list(reversed(st.get("log") or []))}
