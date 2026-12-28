"""The medical room: you decide how a hurt player comes back.

  rest      back on time, no risk
  push      back sooner, but the injury can flare up at the end and cost more than it saved
  operate   out longer, and the injury is gone for good (long injuries only)
  hurt      he plays today, worse than usual, and every game can make it worse

A long injury that never got an operation can leave a weak spot: for two years he gets hurt more easily, in the same
place. In the playoffs other clubs play their men hurt too, and nobody hears about it until the season is over.

The night-by-night part (does he make it worse?) runs after every game, in world/injuries.py.
State: ``session.medical`` {"for", "log", "seen", "long", "hidden", "season", "told"}; ``player._med`` is his plan.
"""
from __future__ import annotations

import logging
import math
import random
from typing import Any, Dict, List, Optional, Tuple

from app.sim_engine.world import injuries as inj

_log = logging.getLogger(__name__)

HURT_MAX = 14          # more games left than this and no doctor lets him play
OPERATE_BY = 8         # games into the injury
WEAK = {"rest": 0.45, "push": 0.60}


def _ce():
    from services import contract_economy as ce

    return ce


def _uid(s: Any) -> str:
    return str(getattr(s, "user_team_id", "") or "")


def _season(s: Any) -> int:
    return int(getattr(s, "season_calendar_year", 0) or 0)


def _day(s: Any) -> int:
    return _season(s) * 400 + int(getattr(s, "calendar_cursor", 0) or 0)


def _teams(s: Any) -> Dict[str, Any]:
    return {str(k): v for k, v in (getattr(s, "team_by_id", None) or {}).items()}


def _rng(s: Any, *k: Any) -> random.Random:
    return random.Random("|".join([str(getattr(s, "session_id", "")), "med", *map(str, k)]))


def state(s: Any) -> Dict[str, Any]:
    st = getattr(s, "medical", None)
    if not isinstance(st, dict) or st.get("for") != _uid(s):
        st = s.medical = {"for": _uid(s), "log": [], "seen": [], "long": {}, "hidden": [], "season": _season(s), "told": 0}
    return st


def _men(t: Any) -> List[Any]:
    out, seen = [], set()
    for a in ("roster", "injured_reserve"):
        for p in getattr(t, a, None) or []:
            if id(p) not in seen:
                seen.add(id(p))
                out.append(p)
    return out


def _left(p: Any) -> int:
    return int(inj.injury_games_remaining(p) or 0)


def _label(p: Any) -> str:
    return str(getattr(p, inj.INJURY_LABEL_KEY, "") or "Injury")


def _feel(p: Any, d: float) -> None:
    ps = getattr(p, "psych", None)
    if ps is not None:
        ps.morale = max(0.05, min(1.0, float(getattr(ps, "morale", 0.6) or 0.6) + d))


def _agent(s: Any, p: Any, d: float, text: str) -> None:
    try:
        from services import agent_desk

        agent_desk.move(s, agent_desk._agent(p, s), d, text)
    except Exception:
        _log.debug("agent trust not moved", exc_info=True)


def _popup(s: Any, key: str, headline: str, body: str, tone: str = "info") -> None:
    try:
        from services.user_season_alerts import _popup as show

        show(s, f"medical:{key}", {"headline": headline, "summary": body, "body": body, "source_label": "Medical room", "theme": tone, "event_type": "medical",
                                   "summer": str(getattr(s, "phase", "")) not in ("regular", "preseason", "playoffs"), "actions": [{"id": "open_medical", "label": "Open the medical room"}]})
    except Exception:
        _log.debug("medical popup failed", exc_info=True)


# ------------------------------------------------------------------ the doctors' numbers
def _care(t: Any) -> float:
    """Below 1 is a good medical room."""
    from services.club_building import fx

    return max(0.75, min(1.25, float(fx(t, "injury")) ** 2))


def wants_to_play(s: Any, p: Any) -> bool:
    big = str(getattr(s, "phase", "")) in ("playoffs", "playoff_ready")
    return _rng(s, "wish", p.id, inj.injury_event_count(p)).random() < (0.85 if big else 0.55)


def options(s: Any, t: Any, p: Any) -> List[Dict[str, Any]]:
    n, care, age = _left(p), _care(t), _ce()._player_age(p)
    label, major = _label(p), inj.injury_tier(p) == "major"
    first = int(getattr(p, inj.INJURY_ORIGINAL_GAMES_KEY, 0) or n)
    head = label == "Concussion"
    old = 0.07 if age >= 32 else 0.0
    weak = f"{round(100 * WEAK['rest'])} in 100 that it leaves a weak spot." if major else "No risk."
    out = [{"key": "rest", "label": "Rest", "games": n, "risk": 0, "ok": True, "line": f"Back when he is ready. {weak}"}]
    save = max(1, round(n * 0.30))
    risk = min(0.6, (0.28 + old) * care)
    more = max(2, round(n * 0.6))
    out.append({"key": "push", "label": "Push the rehab", "games": n - save, "risk": round(100 * risk), "cost": more, "ok": n >= 4 and not head,
                "line": "You do not hurry a head injury." if head else "He is almost back already." if n < 4 else f"{round(100 * risk)} in 100 that it flares up, costs {more} more games and leaves a weak spot."})
    if major:
        late = first - n > OPERATE_BY
        out.append({"key": "operate", "label": "Operate", "games": round(n * 1.25), "risk": 0, "ok": not late, "line": "Too late now. It had to happen in the first weeks." if late else "Out longer, but no weak spot after."})
    drop = min(6, 2 + math.ceil(n / 5))
    total = min(0.65, (0.08 + 0.026 * n + (0.12 if major else 0.0) + old) * care)
    out.append({"key": "hurt", "label": "Play hurt", "games": 0, "risk": round(100 * total), "drop": drop, "last": math.ceil(n * 1.5), "ok": n <= HURT_MAX and not head and label != "Illness",
                "line": "No doctor lets him play with a head injury." if head else "He is ill. Let him sleep." if label == "Illness" else f"Too badly hurt. Ask again when he has {HURT_MAX} games left." if n > HURT_MAX
                else f"{drop} overall worse for {math.ceil(n * 1.5)} games. {round(100 * total)} in 100 that he makes it worse."})
    return out


def _start_hurt(s: Any, t: Any, p: Any, o: Dict[str, Any], secret: bool = False) -> None:
    from app.sim_engine.franchise.storyline_conduct import apply_temporary_ovr_modifier

    n = _left(p)
    label, tier = _label(p), inj.injury_tier(p) or "moderate"
    if tier == "major":
        state(s)["long"].setdefault(str(p.id), {"label": label, "plan": "push"})
    inj.clear_injury(p)
    inj._set_health_status(p, None)
    for flag in ("injured", "on_ir", "is_ir"):
        if hasattr(p, flag):
            setattr(p, flag, False)
    p._med = {"plan": "hurt", "left": o["last"], "of": o["last"], "risk": 1 - (1 - o["risk"] / 100) ** (1 / max(1, o["last"])), "back": max(6, round(n * 1.6)), "label": label, "tier": tier, "drop": o["drop"], "season": _season(s), "day": _day(s)}
    p._hurt_edge = -float(o["drop"])
    apply_temporary_ovr_modifier(p, source="medical", amount=-o["drop"], reason="Playing hurt" if not secret else "Not at his best", duration_games=o["last"], storyline_id=f"med:{p.id}:{_day(s)}")


def _suit_up(s: Any, t: Any, p: Any) -> None:
    """Off injured reserve and back into the lines."""
    try:
        from services.lineup_integrity import reconcile_user_lineup
        from services.roster_transactions import activate_healthy_from_ir

        activate_healthy_from_ir(t, getattr(getattr(s, "sim", None), "league", None))
        reconcile_user_lineup(s, prefer_ids=[str(p.id)], reason="medical_room")
    except Exception:
        _log.exception("lineup not updated")


def after_playoff_game(s: Any, home: Any, away: Any, rng: random.Random) -> None:
    _playoff_night(s, home, away, rng)
    tick(s)      # the daily round does not run in the playoffs


def _playoff_night(s: Any, home: Any, away: Any, rng: random.Random) -> None:
    """Playoff nights hurt and heal men too. Nothing counted injuries down in the playoffs, so a star two games
    from returning in April missed the whole run, and nobody could get hurt."""
    from services import franchise_sim as fs

    day = int(getattr(s, "calendar_cursor", 0) or 0)
    for t in (home, away):
        fs._heal_farm_players(t)
        for p in list(getattr(t, "roster", None) or []):
            if _left(p) > 0:
                inj.tick_games_missed(p)
    if not getattr(s, "injuries_enabled", True):
        return
    for t in (home, away):
        tid = str(getattr(t, "team_id", "") or getattr(t, "id", ""))
        for name, tier, games, pid in inj.maybe_injure_roster_subset(t, rng, s.chaos_index, max_checks=8, rate_mult=fs._governance_injury_mult(s), opponent=fs._franchise_team_abbrev(away if t is home else home)):
            fs._franchise_log_injury_and_ui(s, player_id=pid, player_name=name, team_id=tid, team_abbrev=fs._franchise_team_abbrev(t), tier=str(tier), games=int(games), injury_type=str(tier), calendar_day=day, game_day_injury=tid == _uid(s))


# ------------------------------------------------------------------ once a day
def tick(s: Any) -> None:
    if _uid(s) not in _teams(s):
        return
    st = state(s)
    me = _teams(s)[_uid(s)]
    phase = str(getattr(s, "phase", "") or "")
    _weak_spots(s, st)
    for p in _men(me):
        m = getattr(p, "_med", None)
        n = _left(p)
        if isinstance(m, dict):
            _follow(s, st, me, p, m, n)
        key = f"{p.id}:{inj.injury_event_count(p)}"
        if n >= 6 and key not in st["seen"]:
            st["seen"] = (st["seen"] + [key])[-80:]
            top = sorted((_ce()._player_ovr(q) for q in me.roster), reverse=True)[:9]
            if phase in ("regular", "playoffs", "playoff_ready") and top and _ce()._player_ovr(p) >= top[-1]:
                name = _ce()._player_name(p)
                wish = "He wants to play as soon as he can." if wants_to_play(s, p) else "He wants to take his time."
                _popup(s, key, f"{name} is out {n} games", f"{_label(p)}. {wish} You choose: rest, push the rehab" + (", operate" if inj.injury_tier(p) == "major" else "") + ", or play him hurt.", "warning")
    if phase == "playoffs":
        _others_play_hurt(s, st)
    elif phase in ("post_cup", "offseason") and st["hidden"] and st["told"] != _season(s):
        _reveal(s, st)
    if st["season"] != _season(s):
        st["season"], st["hidden"] = _season(s), []


def _follow(s: Any, st: Dict[str, Any], t: Any, p: Any, m: Dict[str, Any], n: int) -> None:
    name = _ce()._player_name(p)
    if m["season"] != _season(s) or str(getattr(s, "phase", "")) in ("post_cup", "offseason"):
        p._med, p._hurt_edge = None, 0.0
        return
    if m["plan"] == "hurt" and m.get("end"):
        bad = m["end"] == "worse"
        _write(s, st, p, "hurt", not bad, f"He made it worse and is out {n} games" if bad else "He played through it and is healthy now")
        p._med, p._hurt_edge = None, 0.0
        if bad:
            slow = not m.get("wish", True)
            _feel(p, -0.20 if slow else -0.06)
            _agent(s, p, -6.0 if slow else -2.0, f"{name} got worse because he played hurt")
            _popup(s, f"worse:{p.id}:{_day(s)}", f"{name} made it worse", f"{m['label']} again, and now he is out {n} games." + (" He told you he was not ready." if slow else " He wanted to play."), "danger")
        return
    if m["plan"] == "push" and not m.get("rolled") and n <= 1:
        m["rolled"] = True
        if _rng(s, "flare", p.id, inj.injury_event_count(p)).random() < m["risk"]:
            setattr(p, inj.GAMES_KEY, n + m["cost"])
            p._weak_spot = {"part": inj.body_part(_label(p)), "until": _season(s) + 2}
            _write(s, st, p, "push", False, f"It flared up and he needed {m['cost']} more games")
            _popup(s, f"flare:{p.id}:{_day(s)}", f"{name} is not ready", f"You pushed the rehab and the injury flared up. He needs {m['cost']} more games.", "danger")
        else:
            _write(s, st, p, "push", True, "He came back early and it held")
    if n <= 0 and m["plan"] != "hurt":
        p._med = None


def _write(s: Any, st: Dict[str, Any], p: Any, plan: str, good: bool, text: str) -> None:
    from services.gm_powers import _iso

    st["log"] = ([{"name": _ce()._player_name(p), "plan": plan, "good": good, "text": text, "iso": str(_iso(s))}] + st["log"])[:14]


def _weak_spots(s: Any, st: Dict[str, Any]) -> None:
    """A long injury that healed without an operation can come back."""
    men = None
    for t in _teams(s).values():
        for p in _men(t):
            if _left(p) > 0 and inj.injury_tier(p) == "major":
                m = getattr(p, "_med", None)
                st["long"][str(p.id)] = {"label": _label(p), "plan": m["plan"] if isinstance(m, dict) else "rest"}
    for pid, x in list(st["long"].items()):
        if men is None:
            men = {str(p.id): (p, tid) for tid, t in _teams(s).items() for p in _men(t)}
        got = men.get(pid)
        if got is None:
            del st["long"][pid]
            continue
        p, tid = got
        if _left(p) > 0 or isinstance(getattr(p, "_med", None), dict):
            continue
        del st["long"][pid]
        roll = _rng(s, "weak", pid, inj.injury_event_count(p)).random()
        if roll < WEAK.get(x["plan"], 0.0) * (1.0 if tid == _uid(s) else 0.6):
            p._weak_spot = {"part": inj.body_part(x["label"]), "until": _season(s) + 2}


def _others_play_hurt(s: Any, st: Dict[str, Any]) -> None:
    ce = _ce()
    for tid, t in _teams(s).items():
        if tid == _uid(s):
            continue
        for p in _men(t):
            n = _left(p)
            if not 1 <= n <= 10 or ce._player_ovr(p) < 83 or p not in t.roster:
                continue
            key = f"{p.id}:{inj.injury_event_count(p)}:h"
            if key in st["seen"]:
                continue
            st["seen"] = (st["seen"] + [key])[-80:]
            o = next(x for x in options(s, t, p) if x["key"] == "hurt")
            if o["ok"] and _rng(s, "their", key).random() < 0.6:
                label = _label(p)
                _start_hurt(s, t, p, o, secret=True)
                st["hidden"].append({"id": str(p.id), "name": ce._player_name(p), "club": str(getattr(t, "name", "")), "ovr": round(ce._player_ovr(p)), "label": label})


def _reveal(s: Any, st: Dict[str, Any]) -> None:
    st["told"] = _season(s)
    rows = sorted(st["hidden"], key=lambda x: -x["ovr"])[:3]
    text = ". ".join(f"{x['name']} of the {x['club']}: {x['label'].lower()}" for x in rows)
    _popup(s, f"hidden:{_season(s)}", f"{rows[0]['name']} played the playoffs hurt", f"Now it comes out. {text}.", "info")


# ------------------------------------------------------------------ the desk
def _body(s: Any, t: Any, p: Any) -> Dict[str, Any]:
    from services.trade_trees import _face

    ce = _ce()
    return {"id": str(p.id), "name": ce._player_name(p), "pos": ce._player_pos(p), "age": ce._player_age(p), "ovr": round(ce._player_ovr(p)), "face": _face(p)}


def payload(s: Any) -> Dict[str, Any]:
    from services.club_building import ensure

    st, t = state(s), _teams(s)[_uid(s)]
    out, tough, weak = [], [], []
    for p in _men(t):
        n, m = _left(p), getattr(p, "_med", None)
        if n > 0:
            first = int(getattr(p, inj.INJURY_ORIGINAL_GAMES_KEY, 0) or n)
            out.append({**_body(s, t, p), "label": _label(p), "cause": str(getattr(p, inj.INJURY_CAUSE_KEY, "") or ""), "part": inj.body_part(_label(p)), "tier": inj.injury_tier(p) or "minor", "left": n, "of": max(first, n),
                        "wish": wants_to_play(s, p), "plan": m["plan"] if isinstance(m, dict) else "rest", "locked": isinstance(m, dict) and m["plan"] == "operate", "options": options(s, t, p)})
        elif isinstance(m, dict) and m["plan"] == "hurt" and not m.get("end"):
            tough.append({**_body(s, t, p), "label": m["label"], "part": inj.body_part(m["label"]), "left": m["left"], "drop": m["drop"], "risk": round(100 * (1 - (1 - m["risk"]) ** m["left"]))})
        w = getattr(p, "_weak_spot", None)
        if isinstance(w, dict) and w["until"] >= _season(s):
            weak.append({**_body(s, t, p), "part": w["part"], "until": w["until"]})
    out.sort(key=lambda x: (-x["ovr"], x["name"]))
    done = str(getattr(s, "phase", "")) in ("post_cup", "offseason")
    return {"hurt": out, "tough": tough, "weak": weak, "log": st["log"][:8], "room": int(ensure(s)["clubs"][_uid(s)]["rooms"]["medical"]["level"]), "hidden": sorted(st["hidden"], key=lambda x: -x["ovr"])[:8] if done else []}


def act(s: Any, body: Dict[str, Any]) -> Dict[str, Any]:
    t = _teams(s).get(_uid(s))
    pid, do = str(body.get("player_id") or ""), str(body.get("do") or "")
    p = next((q for q in _men(t) if str(q.id) == pid), None)
    name = _ce()._player_name(p) if p is not None else ""
    m = getattr(p, "_med", None)
    if p is not None and do == "sit" and isinstance(m, dict) and m["plan"] == "hurt" and not m.get("end"):
        inj._set_player_injured(p, m["tier"], max(1, round(m["left"] * 0.6)), source="medical", label=m["label"], cause="")
        p._med, p._hurt_edge = None, 0.0
        _drop_modifier(p)
        _suit_up(s, t, p)
        return {"ok": True, "message": f"{name} rests now. Out {_left(p)} games."}
    if p is None or _left(p) < 1:
        return {"ok": False, "message": "He is not hurt any more."}
    if isinstance(m, dict) and m["plan"] == "operate":
        return {"ok": False, "message": "He already had the operation."}
    o = next((x for x in options(s, t, p) if x["key"] == do), None)
    if o is None or not o["ok"]:
        return {"ok": False, "message": o["line"] if o else "The doctors do not know that plan."}
    if isinstance(m, dict) and m["plan"] == do:
        return {"ok": False, "message": "That is already the plan."}
    wish = wants_to_play(s, p)
    if isinstance(m, dict) and m["plan"] == "push" and do == "rest":
        return {"ok": False, "message": "The rehab is under way. Slowing down now changes nothing."}
    if do == "hurt":
        _start_hurt(s, t, p, o)
        p._med["wish"] = wish
        _suit_up(s, t, p)
        _feel(p, 0.05 if wish else -0.12)
        if not wish:
            _agent(s, p, -3.0, f"You made {name} play hurt")
        return {"ok": True, "message": f"{name} can play tonight. {'He is happy to be back.' if wish else 'He did not want this.'}"}
    if do == "rest":
        p._med = None
        return {"ok": True, "message": f"{name} takes his time."}
    setattr(p, inj.GAMES_KEY, o["games"])
    p._med = {"plan": do, "risk": o["risk"] / 100, "cost": o.get("cost", 0), "season": _season(s), "day": _day(s)}
    if do == "push" and not wish:
        _feel(p, -0.06)
    if do == "operate":
        setattr(p, inj.INJURY_ORIGINAL_GAMES_KEY, max(o["games"], int(getattr(p, inj.INJURY_ORIGINAL_GAMES_KEY, 0) or 0)))
    return {"ok": True, "message": f"{name}: {'operation done' if do == 'operate' else 'hard rehab started'}. Out {o['games']} games."}


def _drop_modifier(p: Any) -> None:
    from app.sim_engine.franchise.storyline_conduct import _ensure_modifiers

    for x in _ensure_modifiers(p):
        if x.get("source") == "medical" and not x.get("resolved"):
            x["resolved"], x["games_remaining"] = True, 0
