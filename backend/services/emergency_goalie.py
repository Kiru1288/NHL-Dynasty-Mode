"""The emergency goalie: a local with an ordinary job who sits in your building every home night, for either club.

You pick one of three each season. About every second season both goalies of one club go down in the warm-up of one of your home
games, and he has to play: for you, or against you. He is a real player for that one game (simulated or watched), then he goes home.

State: ``session.ebug`` = {"for", "season", "men": [...], "pick", "day": earliest night or None, "side": "us"|"them",
"night": {"day", "team", "pid", "opp", "talk"} | None, "past": [...]}.
"""
from __future__ import annotations

import copy
import logging
import random
from typing import Any, Dict, List, Optional

_log = logging.getLogger(__name__)
CHANCE, THEIRS = 0.55, 0.4
FIRST = "Dave Marty Scott Jorge Kenny Pete Lars Vince Gord Tomas Eddie Walt Colin Ray Andre Mick Stefan Barry Luca Doug".split()
LAST = "Pruitt Hanley Okafor Lindqvist Marchetti Boyle Dvorsky Penner Castellano Whitlock Tran Kowalchuk Bisson Haugen Reyes Mulgrew Novak Fairbanks Osei Tillman".split()
JOBS = (  # job, the line about him, (lowest, highest) rating, lift when he is told to enjoy it
    ("Zamboni driver", "He drives the ice machine here. He has watched every game from the tunnel for years.", (57, 64), 10),
    ("Accountant", "He played four years of college hockey and still never misses a practice.", (63, 69), 4),
    ("School teacher", "Half of his class comes to every game.", (58, 65), 8),
    ("Firefighter", "Nothing makes him nervous. He plays on Tuesdays at midnight.", (60, 66), 6),
    ("Pizza cook", "He stops everything except the late orders.", (55, 62), 13),
    ("Goalie coach for kids", "He knows exactly what to do. His knees do not agree.", (62, 68), 5),
    ("Bus driver", "He drives the visitors to the rink on game days.", (56, 63), 11),
    ("University student", "He is the third goalie of the university team and always has an exam tomorrow.", (61, 68), 6),
    ("Plumber", "He fixed the showers in your room last week.", (57, 65), 9),
)


def _uid(s: Any) -> str:
    return str(getattr(s, "user_team_id", "") or "")


def _season(s: Any) -> int:
    return int(getattr(s, "season_calendar_year", 0) or 0)


def _today(s: Any) -> int:
    return int(getattr(s, "calendar_cursor", 0) or 0)


def _teams(s: Any) -> Dict[str, Any]:
    return {str(k): v for k, v in (getattr(s, "team_by_id", None) or {}).items()}


def _rng(s: Any, *salt: Any) -> random.Random:
    return random.Random("|".join(map(str, (getattr(s, "session_id", ""), "ebug", _uid(s), *salt))))


def _men(s: Any, keep: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rng, out = _rng(s, _season(s), "men"), []
    if keep:
        out.append({**keep, "age": keep["age"] + 1, "back": True})
    for job, line, (lo, hi), lift in rng.sample([j for j in JOBS if not keep or j[0] != keep["job"]], 3 - len(out)):
        out.append({"id": f"{_season(s)}-{len(out)}", "name": f"{rng.choice(FIRST)} {rng.choice(LAST)}", "age": rng.randint(20, 23) if "student" in job else rng.randint(27, 44),
                    "job": job, "line": line, "ovr": rng.randint(lo, hi), "lift": lift, "seed": rng.randint(1, 2**40)})
    return out


def state(s: Any) -> Dict[str, Any]:
    st = getattr(s, "ebug", None)
    if not isinstance(st, dict) or st["for"] != _uid(s):
        st = s.ebug = {"for": _uid(s), "season": 0, "men": [], "pick": None, "day": None, "side": "us", "night": None, "past": []}
    if st["season"] != _season(s) and str(getattr(s, "phase", "")) in ("preseason", "regular") and not st["night"]:
        old = next((m for m in st["men"] if m["id"] == st["pick"]), None)
        hero = old if old and any(p["name"] == old["name"] for p in st["past"]) and old["age"] < 46 else None
        rng = _rng(s, _season(s), "night")
        st.update(season=_season(s), men=_men(s, hero), pick=None, day=rng.randint(20, 165) if rng.random() < CHANCE else None, side="them" if rng.random() < THEIRS else "us")
    return st


def _man(st: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    return next((m for m in st["men"] if m["id"] == st["pick"]), st["men"][0] if st["men"] else None)


def _due(s: Any, st: Dict[str, Any], home: str, day: int, playoff: bool) -> bool:
    return bool(st["day"] is not None and not st["night"] and not playoff and home == _uid(s) and day >= st["day"] and str(getattr(s, "phase", "")) == "regular")


# ------------------------------------------------------------------ the one-night player
def _make(s: Any, man: Dict[str, Any], tid: str, ovr: int) -> Any:
    from app.sim_engine.entities.player import IdentityBio, Player, Position, Shoots
    from services.real_nhl_roster_importer import align_attribute_ovr_to_target

    model = next(p for t in _teams(s).values() for p in t.roster if str(getattr(getattr(p, "position", None), "value", "")) == "G")
    team = _teams(s)[_uid(s)]
    who = IdentityBio(name=man["name"], age=man["age"], birth_year=_season(s) - man["age"], birth_country="CAN", birth_city=str(getattr(team, "city", "") or "Home"), height_cm=183,
                      weight_kg=86, position=Position.G, shoots=Shoots.L, draft_year=0, draft_round=0, draft_pick=0)
    p = Player(identity=who, backstory=copy.deepcopy(model.backstory), ratings=dict(model.ratings), rng_seed=man["seed"] % 2_000_000_000, pool_context="nhl", enforce_floor_on_init=False)
    try:
        align_attribute_ovr_to_target(p, ovr / 99.0, rounds=8)
    except Exception:
        _log.debug("emergency goalie ratings not aligned", exc_info=True)
    for _ in range(12):                                     # whatever the helper left over
        p._ovr_memo = None
        now = float(p.ovr())
        now = now * 99.0 if now <= 1.5 else now
        if abs(now - ovr) < 0.7:
            break
        p.ratings = {k: max(20.0, min(99.0, float(v) * ovr / max(1.0, now))) for k, v in p.ratings.items()}
    p._ovr_memo = None
    p.id = f"EBUG_{tid}_{_season(s)}"
    p.overall, p.potential, p.sweater_number, p.avatar_seed = float(ovr), ovr / 99.0, _rng(s, man["id"], "no").choice((40, 60, 70, 80, 90)), man["seed"]
    p.contract = {"aav_m": 0.0, "cap_hit_m": 0.0, "salary_m": 0.0, "base_salary_m": 0.0, "years_remaining": 1, "years": 1, "contract_type": "ATO", "type": "ATO"}
    p.cap_hit_m = p.aav_m = 0.0
    p.in_minors = p.is_buried = False
    p.roster_location, p.line_role, p.is_emergency = "nhl", "G1", True
    return p


def dress(s: Any, home: str, away: str, day: int, playoff: bool = False) -> None:
    """Called right before any game is built, simulated or watched. Safe to call twice."""
    try:
        if str(home) != _uid(s):
            return
        st = state(s)
        if not _due(s, st, str(home), int(day), playoff):
            return
        man, tid = _man(st), str(home if st["side"] == "us" else away)
        talk = str(st.pop("talk", "") or "calm")
        ovr = man["ovr"] + (3 if talk == "calm" else _rng(s, _season(s), "nerve").randint(-5, man["lift"] + 4)) if st["side"] == "us" else man["ovr"] + 3
        team = _teams(s)[tid]
        p = _make(s, man, tid, ovr)
        team.roster.append(p)
        team._ebug = p
        st["pick"] = man["id"]
        st["night"] = {"day": int(day), "team": tid, "pid": p.id, "opp": str(away if st["side"] == "us" else home), "talk": talk, "away": str(away)}
    except Exception:
        _log.exception("emergency goalie not dressed")


def _strip(s: Any, tid: str) -> None:
    team = _teams(s).get(tid)
    if team is not None:
        team.roster = [p for p in team.roster if not getattr(p, "is_emergency", False)]
        team._ebug = None


def _after(s: Any, st: Dict[str, Any]) -> None:
    n, man = st["night"], _man(st)
    _strip(s, n["team"])
    st["night"], st["day"] = None, None
    row = (getattr(s, "player_season_stats", None) or {}).get(n["pid"]) or {}
    shots, against = int(row.get("shots_against") or row.get("sa") or 0), int(row.get("goals_against") or row.get("ga") or 0)
    if not shots:
        return
    won, us = int(row.get("wins") or row.get("w") or 0) > 0, n["team"] == _uid(s)
    name = lambda t: getattr(_teams(s).get(t), "name", "")
    st["past"] = [{"season": _season(s), "name": man["name"], "job": man["job"], "us": us, "won": won, "saves": shots - against, "shots": shots, "opp": name(n["away"])}, *st["past"]][:12]
    line = f"{man['name']}, {man['job'].lower()}, stopped {shots - against} of {shots} shots"
    if us and won:
        head, body, fans = f"The {man['job'].lower()} wins the game", f"{line} and beat the {name(n['away'])}. The whole building sang his name. His stick is on its way to the Hall of Fame. Your own goalies are fine again.", 6.0
    elif us:
        head, body, fans = f"{man['name']} gave you everything", f"{line}. You lost, but your fans stood and clapped until he had left the ice. Your own goalies are fine again.", 2.0
    elif won:
        head, body, fans = "Your own emergency goalie beat you", f"{line} for the {name(n['away'])}, in your building. He said sorry on his way out.", -1.0
    else:
        head, body, fans = "You beat your own emergency goalie", f"{line} for the {name(n['away'])}. He is back at work tomorrow.", 1.0
    _fans(s, fans)
    _pop(s, "after", head, body, us and won)


def _fans(s: Any, by: float) -> None:
    try:
        from services.gm_powers import _effects

        _effects(s, _uid(s), "", {"fan_confidence": by})
    except Exception:
        _log.debug("emergency goalie fans failed", exc_info=True)


def _pop(s: Any, key: str, headline: str, body: str, good: bool) -> None:
    try:
        from services.user_season_alerts import _popup

        _popup(s, f"ebug:{_season(s)}:{key}", {"headline": headline, "summary": body, "body": body, "source_label": "Emergency goalie", "theme": "success" if good else "info", "event_type": "ebug",
                                               "actions": [{"id": "open_ebug", "label": "Talk to him" if key == "tonight" else "See his night"}]})
    except Exception:
        _log.debug("emergency goalie popup failed", exc_info=True)


def tonight(s: Any) -> Optional[Dict[str, Any]]:
    """Today's game, when it is the night."""
    from app.sim_engine.league.schedule_generator import _safe_slot_team_id
    from services.player_tracking_sim import _find_user_slot

    st = state(s)
    if st["night"]:
        return {"us": st["night"]["team"] == _uid(s), "opp": getattr(_teams(s).get(st["night"]["away"]), "name", ""), "talk": st["night"]["talk"], "set": True}
    if st["day"] is None or _today(s) < st["day"] or str(getattr(s, "phase", "")) != "regular":
        return None
    slot = _find_user_slot(s)
    if slot is None or not _due(s, st, str(_safe_slot_team_id(slot, "home_id")), _today(s), bool(getattr(slot, "is_playoff", False))):
        return None
    return {"us": st["side"] == "us", "opp": getattr(_teams(s).get(str(_safe_slot_team_id(slot, "away_id"))), "name", ""), "talk": st.get("talk", ""), "set": False}


def tick(s: Any) -> None:
    st = state(s)
    if st["night"] and (_today(s) > st["night"]["day"] or st["season"] != _season(s) or str(getattr(s, "phase", "")) != "regular"):
        _after(s, st)
        st = state(s)
    if not st["men"] or st["day"] is None:
        return
    t = tonight(s)
    if t and not t["set"]:
        man = _man(st)
        st["pick"] = man["id"]
        if t["us"]:
            _pop(s, "tonight", "Both your goalies are hurt", f"It happened in the warm-up. {man['name']}, {man['job'].lower()}, has to play for you tonight against the {t['opp']}.", False)
        else:
            _pop(s, "tonight", f"The {t['opp']} have no goalie left", f"By the rules, your emergency goalie has to help them. {man['name']}, {man['job'].lower()}, plays against you tonight.", False)


def payload(s: Any) -> Dict[str, Any]:
    st = state(s)
    t = tonight(s)
    return {"men": [{k: m.get(k) for k in ("id", "name", "age", "job", "line", "ovr", "lift", "seed", "back")} for m in st["men"]], "pick": st["pick"], "tonight": t, "past": st["past"],
            "man": _man(st), "open": st["pick"] is None and t is None and bool(st["men"])}


def act(s: Any, body: Dict[str, Any]) -> Dict[str, Any]:
    st, do = state(s), str(body.get("do") or "")
    if do == "pick":
        if st["pick"] is not None:
            raise ValueError("You already have your man for this season.")
        man = next((m for m in st["men"] if m["id"] == str(body.get("id") or "")), None)
        if man is None:
            raise ValueError("He is not on the list.")
        st["pick"] = man["id"]
        return {"ok": True, "message": f"{man['name']} has a seat in your building every home night."}
    if do == "talk":
        t = tonight(s)
        if not t or t["set"] or not t["us"]:
            raise ValueError("There is nothing to tell him now.")
        st["talk"] = "wild" if body.get("how") == "wild" else "calm"
        return {"ok": True, "message": "He nods and puts his mask on."}
    raise ValueError("Unknown choice.")
