"""Career years: who is having one, why, and whether it lasts.

Every few days each NHL skater is read on two things the game engine cannot see by itself:

* the spot   his line's chemistry, how well he suits his club's system and how good his linemates
             are next to him. A depth player who fits all of it slowly catches fire (``heat``).
* the deal   last year of his contract with nothing signed. A driven man plays above himself, a
             nervous one below. Signing ends it.

The third reason, shooting luck, is drawn by the engine (progression/career_year). The next season
``_settle`` decides what stays: his overall, his character and his commitment say whether a
contract-year player keeps his level, slips back, or takes his foot off.

Everything sits on the player as ``_career_year`` (this season) and ``career_years`` (past ones).
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional, Tuple

from app.sim_engine.progression import career_year as CY

_log = logging.getLogger(__name__)
EVERY = 4            # days between two reads
MIN_GP = 20          # before that nobody talks about a career year
BIG = 1.30           # scoring next to what his rating says: a career year
SPOT_INV, SPOT_FIN = 0.46, 0.24
DEAL_INV, DEAL_FIN = 0.27, 0.10
PP_MAN = 150          # seconds of power play a game that make a scoring year on their own
WARM, COOL = 0.055, 0.10     # heat gained a game in the right spot, lost a game outside it
GOOD_SPOT, PERFECT_SPOT, POOR_SPOT = 69.0, 74.0, 59.0     # about the best fifth, the best tenth and the worst fifth of the league


def _d():
    from services import drama_events
    return drama_events


def _n(v: Any, default: float = 0.0) -> float:
    try:
        return float(v if v is not None else default)
    except (TypeError, ValueError):
        return default


def _clip(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


# ------------------------------------------------------------------------- reading him
def nature(session: Any, pid: str) -> Dict[str, float]:
    soul = ((getattr(session, "universe_players", None) or {}).get(pid) or {}).get("personality") or {}
    return {k: _n(soul.get(k), base) for k, base in
            (("character", 55), ("competitiveness", 50), ("coachability", 55), ("resilience", 50), ("volatility", 40), ("ego", 40))}


def commitment(soul: Dict[str, float]) -> float:
    """0-100: does he do the work when nobody is making him?"""
    return 0.45 * soul["character"] + 0.30 * soul["competitiveness"] + 0.25 * soul["coachability"]


def work_rate(session: Any, pid: str) -> float:
    """His commitment next to everybody else's: 52 is the middle of the league, 66 the top sixth, 38 the bottom sixth."""
    raw, size = commitment(nature(session, pid)), len(getattr(session, "universe_players", None) or {})
    ref = getattr(session, "_cy_work_ref", None)
    if not isinstance(ref, tuple) or ref[0] != size:
        vals = [commitment(nature(session, k)) for k in (getattr(session, "universe_players", None) or {})]
        mean = sum(vals) / len(vals) if vals else 0.0
        sd = (sum((v - mean) ** 2 for v in vals) / len(vals)) ** 0.5 if len(vals) >= 50 else 0.0
        ref = (size, mean, sd)
        session._cy_work_ref = ref
    return _clip(52 + 14 * (raw - ref[1]) / ref[2], 0.0, 100.0) if ref[2] > 0.5 else raw


def playing_for_deal(p: Any) -> bool:
    """Last year of his contract and nothing signed for after it."""
    from app.sim_engine.economy.cap_engine import pending_extension_cap_hit_millions
    from services.contract_economy import _contract_years_remaining

    if int(_contract_years_remaining(p) or 0) != 1:
        return False
    return float(pending_extension_cap_hit_millions(p) or 0) <= 0


def drive_of(soul: Dict[str, float], age: int, pid: str, year: int) -> float:
    """-0.5 (the contract eats him) to 1 (the season of his life)."""
    v = CY.seeded("cydrive", pid, year).gauss(-0.18, 0.30)
    v += 0.35 * (soul["competitiveness"] - 50) / 50 + 0.20 * (soul["ego"] - 40) / 60
    v += 0.35 * (soul["resilience"] - 50) / 50 - 0.25 * max(0.0, soul["volatility"] - 55) / 45
    if age >= 33:
        v -= 0.10 * (age - 32)
    return _clip(v, -0.5, 1.0)


def _units(roster: List[Any]) -> Dict[int, List[Any]]:
    """Who he plays with, from the last game's lines."""
    groups: Dict[Tuple[str, int], List[Any]] = {}
    for p in roster:
        for kind, key in (("f", "_gm_game_line_idx"), ("d", "_gm_game_pair_idx")):
            v = getattr(p, key, None)
            if v is not None:
                groups.setdefault((kind, int(v)), []).append(p)
                break
    return {id(p): [x for x in men if x is not p] for men in groups.values() for p in men}


def spot_of(team: Any, p: Any, mates: List[Any], systems: Dict[str, str], ovr: float) -> Dict[str, float]:
    """0-100 for the line, the system and the company he keeps, and all three together."""
    from app.sim_engine.systems import tactics as T

    line = _n(getattr(p, "_gm_unit_chem", None), 55.0)
    fits = [T.player_fit(p, c, systems.get(c) or T.DEFAULTS[c]) for c in T.CATEGORY_ORDER if T.SYSTEMS[c]["strength"] == "EV"]
    fits = [f for f in fits if f is not None]
    system = sum(fits) / len(fits) if fits else 55.0
    lift = (sum(_d()._ovr(m) for m in mates) / len(mates) - ovr) if mates else 0.0
    company = _clip(50.0 + 6.0 * lift, 0.0, 100.0)
    return {"line": round(line, 1), "system": round(system, 1), "company": round(company, 1), "mates": round(ovr + lift) if mates else 0,
            "total": round(0.42 * line + 0.33 * system + 0.25 * company, 1)}


def _shooting(session: Any) -> Dict[str, float]:
    tot = {"F": [0.0, 0.0], "D": [0.0, 0.0]}
    d = _d()
    for t in list(getattr(d._league(session), "teams", None) or []):
        for p in list(getattr(t, "roster", None) or []):
            r = (getattr(session, "player_season_stats", None) or {}).get(d._pid(p)) or {}
            k = "D" if str(d._pos(p)).upper() in ("D", "LD", "RD") else "F"
            tot[k][0] += _n(r.get("g"))
            tot[k][1] += _n(r.get("sog"))
    return {k: (g / s if s >= 500 else base) for (k, (g, s)), base in zip(tot.items(), (0.118, 0.055))}


def _going_rate(session: Any) -> Callable[[float, str], float]:
    """Points a game a man of this rating scores this season: the average of everybody near him."""
    d = _d()
    men: Dict[str, List[Tuple[float, float, float]]] = {"F": [], "D": []}
    for t in list(getattr(d._league(session), "teams", None) or []):
        for p in list(getattr(t, "roster", None) or []):
            r = (getattr(session, "player_season_stats", None) or {}).get(d._pid(p)) or {}
            if _n(r.get("gp")) >= 5 and str(d._pos(p)).upper() != "G":
                men["D" if str(d._pos(p)).upper() in ("D", "LD", "RD") else "F"].append((float(d._ovr(p)), _n(r.get("pts")), _n(r.get("gp"))))
    memo: Dict[Tuple[int, str], float] = {}

    def rate(ovr: float, kind: str) -> float:
        key = (round(ovr), kind)
        if key not in memo:
            from app.sim_engine.franchise.storyline_engine import _expected_points_per_game
            pts = gp = 0.0
            for o, a, b in men[kind]:
                w = max(0.0, 1.0 - abs(o - key[0]) / 5.0)
                pts, gp = pts + w * a, gp + w * b
            guess = float(_expected_points_per_game(key[0], kind, 27, False))
            memo[key] = max(0.08, (pts + 40.0 * guess) / (gp + 40.0))
        return memo[key]

    return rate


def _usual(p: Any, avg: float) -> float:
    """The shooting percentage to expect of him: his past seasons, pulled toward an average man."""
    g, s = getattr(p, "_cy_shots", None) or (0.0, 0.0)
    if not s:
        imp = getattr(p, "real_nhl_import_stats", None) or {}
        if isinstance(imp, dict):
            g, s = _n(imp.get("goals") or imp.get("g")), _n(imp.get("shots") or imp.get("sog"))
    return (g + 160.0 * avg) / (s + 160.0) if s > 0 else avg


def judge(p: Any, row: Dict[str, Any], st: Dict[str, Any], avg: float, rate: float) -> None:
    """How far above himself he is scoring, and how much of it a careful club should believe."""
    gp, g, sog = _n(row.get("gp")), _n(row.get("g")), _n(row.get("sog"))
    pts = _n(row.get("pts"), g + _n(row.get("a")))
    exp = rate * gp
    usual = _usual(p, avg)
    st.update(gp=int(gp), g=int(g), pts=int(pts), sog=int(sog), sh=round(100 * g / sog, 1) if sog else 0.0, usual=round(100 * usual, 1),
              pace=round(pts / exp, 2) if exp else 1.0, doubt=0.0, lucky=0.0)
    if gp < 10:
        return
    extra_goals = g - sog * usual
    st["lucky"] = round(_clip(extra_goals / max(4.0, 0.20 * exp), -1.0, 1.0), 2)
    over = pts - exp
    if over <= max(3.0, 0.12 * exp):
        return
    doubt = 0.70 * _clip(extra_goals / over, 0.0, 1.0) + (0.40 if st.get("deal") else 0.0) + 0.25 * _n(st.get("heat"))
    st["doubt"] = round(_clip(doubt, 0.0, 1.0) * _clip(over / (0.45 * exp), 0.3, 1.0) * _clip(gp / 40.0, 0.25, 1.0), 2)


# ------------------------------------------------------------------------- season to season
def _new(session: Any, p: Any, year: int, ovr: float) -> Dict[str, Any]:
    d = _d()
    pid, age = d._pid(p), d._age(p)
    soul = nature(session, pid)
    rng = CY.seeded("cyspark", pid, year)
    return {"year": year, "heat": 0.0, "spot": {}, "spark": round(rng.choice((0.3, 0.6, 0.8, 1.1)) * rng.uniform(0.85, 1.15), 2),
            "drive": round(drive_of(soul, age, pid, year), 2), "deal": False, "signed": False, "inv": 1.0, "fin": 1.0, "carry": 0.0,
            "ovr": round(ovr), "temp": 0, "grown": 0.0, "gp": 0, "told": []}


def _settle(session: Any, p: Any, old: Dict[str, Any], new: Dict[str, Any], ovr: float) -> Optional[Dict[str, Any]]:
    """What is left of last season."""
    from app.sim_engine.progression.league_level import shift_overall
    from app.sim_engine.progression.potential import read_player_potential99

    d = _d()
    pid, age = d._pid(p), d._age(p)
    _set_temp(p, old, 0)
    shots = getattr(p, "_cy_shots", None) or (0.0, 0.0)
    p._cy_shots = (0.6 * shots[0] + _n(old.get("g")), 0.6 * shots[1] + _n(old.get("sog")))
    if not old.get("big") and not (old.get("deal") and _n(old.get("drive")) >= 0.5 and _n(old.get("gp")) >= 30):
        return None
    row = {"year": old["year"], "gp": old.get("gp"), "g": old.get("g"), "pts": old.get("pts"), "sh": old.get("sh"), "usual": old.get("usual"),
           "pace": old.get("pace"), "why": reasons(old), "big": bool(old.get("big")), "after": "", "after_text": ""}
    if old.get("deal"):
        work = work_rate(session, pid)
        keep = _clip(0.02 + 0.55 * (work - 42) / 30 + 0.30 * (ovr - 76) / 14 - 0.05 * max(0, age - 29), 0.05, 0.90)
        roll = CY.seeded("cykeep", pid, old["year"]).random()
        lift = max(1.0, float(old.get("best_temp") or 1))
        if roll < keep:
            got = shift_overall(p, min(lift, max(0.0, float(read_player_potential99(p)) - ovr)), seed=f"cy{old['year']}") if lift else 0.0
            new["carry"] = 0.6
            row["after"], row["after_text"] = "kept", "He signed and kept playing like it." + (f" Overall {round(ovr)} to {round(ovr + got)}." if got >= 0.5 else "")
        elif roll < keep + (1.0 - keep) * _clip(0.50 + (work - 50) / 60, 0.20, 0.80):
            row["after"], row["after_text"] = "normal", "He went back to being the player he was before."
        else:
            loss = -min(2.5, 0.8 + float(old.get("grown") or 0.0) + (0.7 if work < 48 else 0.0))
            got = shift_overall(p, loss, seed=f"cy{old['year']}")
            new["carry"] = -0.5
            row["after"], row["after_text"] = "fell", f"He got paid and took his foot off. Overall {round(ovr)} to {round(ovr + got)}."
    elif _n(old.get("lucky")) >= 0.45:
        row["after"], row["after_text"] = "normal", "The shots that went in that year stopped going in."
    else:
        row["after"] = "open"
        row["after_text"] = "It lasts as long as he stays in the right spot." if "spot" in row["why"] else "Nothing about it was luck. It is up to him now."
    past = [r for r in (getattr(p, "career_years", None) or []) if r.get("year") != row["year"]]
    p.career_years = (past + [row])[-8:]
    return row


def _set_temp(p: Any, st: Dict[str, Any], amount: int) -> None:
    """The few points of overall he plays above himself, shown as a badge like every other form change."""
    if int(st.get("temp") or 0) == amount:
        return
    d, sid = _d(), f"cy{st['year']}"
    d._clear_temp(p, sid)
    if amount:
        d._temp_ovr(p, amount, 120, f"{sid}:{amount}", "Playing for a contract" if amount > 0 else "Contract on his mind")
    st["temp"] = amount
    st["best_temp"] = max(int(st.get("best_temp") or 0), amount)


def reasons(st: Dict[str, Any]) -> List[str]:
    out = []
    if _n(st.get("heat")) * _n(st.get("spark")) >= 0.25:
        out.append("spot")
    if _n(st.get("lucky")) >= 0.45:
        out.append("luck")
    if (st.get("deal") or st.get("signed")) and _n(st.get("drive")) >= 0.3:
        out.append("deal")
    if not out and _n(st.get("pp")) >= PP_MAN:
        out.append("pp")
    return out


# ------------------------------------------------------------------------- the day job
def tick(session: Any) -> None:
    from services.game_rules import value as rule

    if str(getattr(session, "phase", "") or "").lower() != "regular" or not rule(session, "career_years", True):
        return
    d = _d()
    iso, league = d._today_iso(session), d._league(session)
    if not iso or league is None:
        return
    from datetime import date

    day = date.fromisoformat(iso[:10]).toordinal()
    if 0 <= day - int(getattr(session, "_career_years_day", 0) or 0) < EVERY:
        return
    session._career_years_day = day
    year = int(getattr(league, "season_year", 0) or 0)
    avg, rate = _shooting(session), _going_rate(session)
    for team in list(getattr(league, "teams", None) or []):
        try:
            _team(session, team, year, avg, rate, iso)
        except Exception:
            _log.exception("career years failed for one club")


def _team(session: Any, team: Any, year: int, avg: Dict[str, float], rate: Callable[[float, str], float], iso: str) -> None:
    from app.sim_engine.progression.league_level import shift_overall
    from app.sim_engine.progression.potential import read_player_potential99
    from app.sim_engine.systems import tactics as T

    d = _d()
    roster = [p for p in list(getattr(team, "roster", None) or []) if not getattr(p, "retired", False)]
    mates, systems = _units(roster), T.team_systems(team)
    user = d._tid(team) == str(getattr(session, "user_team_id", "") or "")
    stats = getattr(session, "player_season_stats", None) or {}
    for p in roster:
        pos = str(d._pos(p)).upper()
        if pos == "G":
            continue
        ovr, age, pid = float(d._ovr(p)), int(d._age(p)), d._pid(p)
        st = getattr(p, CY.ATTR, None)
        if not isinstance(st, dict) or int(st.get("year") or 0) != year:
            fresh = _new(session, p, year, ovr)
            ended = _settle(session, p, st, fresh, ovr) if isinstance(st, dict) and int(st.get("year") or 0) == year - 1 else None
            st = fresh
            setattr(p, CY.ATTR, st)
            if ended:
                _tell_after(session, team, p, ended, user, ovr, iso)
        row = stats.get(pid) or {}
        played = max(0, int(_n(row.get("gp"))) - int(st.get("gp") or 0))
        rm = CY.room(ovr)
        # the spot
        spot = spot_of(team, p, mates.get(id(p)) or [], systems, ovr)
        st["spot"] = spot
        if played:
            step = _clip((spot["total"] - GOOD_SPOT) / 8.0, -1.0, 1.3)
            st["heat"] = round(_clip(_n(st.get("heat")) + played * step * (WARM if step > 0 else COOL), 0.0, 1.0), 3)
        fire = _n(st["heat"]) * _n(st["spark"]) * rm
        # the deal
        was, now = bool(st.get("deal")), age >= 21 and playing_for_deal(p)
        if was and not now:
            st["signed"] = True
        st["deal"] = now
        drive = _n(st["drive"]) * min(1.0, 0.35 + int(_n(row.get("gp"))) / 25.0)
        push = drive * rm if now else (0.3 * max(0.0, drive) * rm if st.get("signed") else 0.0)
        st["spot_mult"] = round((1 + SPOT_INV * fire) * (1 + SPOT_FIN * fire), 3)
        st["deal_mult"] = round((1 + DEAL_INV * push) * (1 + DEAL_FIN * push), 3)
        carry = _n(st.get("carry")) * rm
        st["inv"] = round((1 + SPOT_INV * fire) * (1 + DEAL_INV * push) * (1 + 0.14 * carry), 3)
        st["fin"] = round((1 + SPOT_FIN * fire) * (1 + DEAL_FIN * push) * (1 + 0.05 * carry), 3)
        kept = getattr(p, "_gm_finish_luck", None)
        st["luck"] = round(float(kept[1]), 3) if isinstance(kept, tuple) and int(kept[0]) == year else 1.0
        _set_temp(p, st, 0 if not now else (2 if push >= 0.62 else 1 if push >= 0.34 else -1 if push <= -0.16 else 0))
        # playing for his money, he also gets better: up to a point and a half, never above his potential
        if now and drive >= 0.45 and age <= 30 and played and int(_n(row.get("gp"))) >= 20 and _n(st.get("grown")) < 1.5 * drive:
            left = float(read_player_potential99(p)) - ovr
            if left >= 0.5:
                st["grown"] = round(_n(st.get("grown")) + max(0.0, shift_overall(p, min(0.5, left), seed=f"cyg{year}{int(_n(st.get('grown')) * 10)}")), 2)
        kind = "D" if pos in ("D", "LD", "RD") else "F"
        judge(p, row, st, avg[kind], rate(ovr, kind))
        st["pp"] = round(_n(row.get("pp_toi_sec")) / max(1, st["gp"]))
        if _n(st["pace"]) >= BIG and int(st["gp"]) >= MIN_GP and int(st["pts"]) >= 18:
            if not st.get("big") or "now" not in st["told"]:
                st["big"] = True
                _tell_now(session, team, p, st, user, ovr, iso)
        elif st.get("big") and _n(st["pace"]) < BIG - 0.12:
            st["big"] = False


# ------------------------------------------------------------------------- telling it
WHY = {"spot": "the line and the system suit him", "luck": "nearly everything he shoots goes in", "deal": "he is playing for a contract", "pp": "he gets big power-play minutes"}


def _and(bits: List[str]) -> str:
    return bits[0] if len(bits) == 1 else ", ".join(bits[:-1]) + " and " + bits[-1]


def _event(session: Any, team: Any, p: Any, kind: str, head: str, text: str, tone: str, user: bool, iso: str) -> None:
    d = _d()
    sid = f"cy_{kind}_{iso}_{d._pid(p)}"
    d._record(session, {
        "id": sid, "storyline_id": sid, "stable_key": sid, "type": f"career_year_{kind}", "category": "career_year", "headline": head, "summary": text,
        "team_id": d._tid(team), "team_abbrev": str(getattr(team, "abbreviation", "") or getattr(team, "abbr", "") or ""), "team_name": d._team_name(team),
        "player_id": d._pid(p), "player_name": d._name(p), "players": [d._name(p)], "related_player_ids": [d._pid(p)], "tone": tone,
        "priority": "MEDIUM", "severity": "medium", "source_label": "Career year", "date": iso, "calendar_iso": iso, "cause_type": "CAREER_YEAR",
    }, user=user, notable=True)


def _tell_now(session: Any, team: Any, p: Any, st: Dict[str, Any], user: bool, ovr: float, iso: str) -> None:
    if "now" in st["told"] or not (user or (ovr >= 78 and int(st["pts"]) >= (25 if reasons(st) else 35))):
        return
    st["told"].append("now")
    d = _d()
    name, why = d._last(p), reasons(st)
    heads = {"deal": [f"{name} picks a good year for it", f"{name} is making himself expensive", f"Contract year, career year for {name}"],
             "luck": [f"Everything {name} shoots goes in", f"{name} cannot miss", f"{name} is shooting the lights out"],
             "pp": [f"The power play runs through {name}", f"{name} cashes in on the power play"],
             "spot": [f"{name} has found his place", f"The right line brings out a new {name}", f"{name} and this system were made for each other"]}
    pick = heads[why[-1]] if why else [f"{name} is having the season of his life", f"Nobody saw this {name} coming", f"Where did this {name} come from?"]
    text = f"{st['g']} goals and {st['pts']} points in {st['gp']} games."
    if why:
        text += f" The {'reasons' if len(why) > 1 else 'reason'}: {_and([WHY[k] for k in why])}."
    _event(session, team, p, "on", CY.seeded(iso, d._pid(p)).choice(pick), text, "positive", user, iso)


def _tell_after(session: Any, team: Any, p: Any, row: Dict[str, Any], user: bool, ovr: float, iso: str) -> None:
    if row["after"] not in ("kept", "fell") or not (user or (ovr >= 80 and row["big"])):
        return
    name = _d()._last(p)
    kept = row["after"] == "kept"
    heads = [f"{name} got paid and has not slowed down", f"The contract changed nothing for {name}", f"{name} is no one-year wonder"] if kept else \
            [f"{name} got his money. Where did he go?", f"{name} looks comfortable. Too comfortable", f"One contract later, a different {name}"]
    _event(session, team, p, "after", CY.seeded(iso, _d()._pid(p)).choice(heads), row["after_text"], "positive" if kept else "negative", user, iso)


# ------------------------------------------------------------------------- the player file
def _word(v: float, cuts: Tuple[float, float], words: Tuple[str, str, str]) -> Tuple[str, str]:
    return (words[0], "good") if v >= cuts[0] else (words[1], "mid") if v >= cuts[1] else (words[2], "bad")


def view(session: Any, p: Any, team: Any) -> Optional[Dict[str, Any]]:
    """This season's three reasons in plain words, for the player file."""
    st = CY.state(p)
    past = [dict(r, why=[WHY[k] for k in r.get("why") or []]) for r in reversed(getattr(p, "career_years", None) or []) if r.get("big") or r.get("after") == "fell"]
    if not st or not st.get("gp"):
        return {"now": None, "past": past} if past else None
    pid, spot = _d()._pid(p), st.get("spot") or {}
    rows = []
    w, tone = _word(_n(spot.get("total")), (GOOD_SPOT, POOR_SPOT), ("Perfect spot" if _n(spot.get("total")) >= PERFECT_SPOT else "Good spot", "Fine", "Wrong spot"))
    rows.append({"key": "spot", "label": "Line and system", "word": w, "tone": tone,
                 "parts": [["Line chemistry", round(_n(spot.get("line")))], ["Fits the system", round(_n(spot.get("system")))], *([["Linemates' overall", spot["mates"]]] if spot.get("mates") else [])]})
    if st["sog"] >= 25:
        luck = _n(st.get("lucky"))
        w, tone = ("Running hot", "good") if luck >= 0.45 else ("Running cold", "bad") if luck <= -0.45 else ("Normal", "mid")
        rows.append({"key": "luck", "label": "Shooting luck", "word": w, "tone": tone, "parts": [["Scores on", f"{st['sh']}%"], ["Usually", f"{st['usual']}%"]]})
    if st.get("deal"):
        dr = _n(st["drive"])
        w, tone = ("Playing for his money", "good") if dr >= 0.45 else ("Feeling the pressure", "bad") if dr < 0 else ("Not affected", "mid")
        parts = [["Contract", "Last year, unsigned"]] + ([["Overall right now", f"{int(st['temp']):+d}"]] if st.get("temp") else [])
        rows.append({"key": "deal", "label": "Contract year", "word": w, "tone": tone, "parts": parts})
    work = work_rate(session, pid)
    last = ""
    if st.get("big"):
        why = reasons(st)
        if "deal" in why:
            last = "Hard worker. He should keep it up after he signs." if work >= 60 else "Could ease off once he is paid." if work < 50 else "Could go either way once he signs."
        elif "luck" in why:
            last = "Not likely to last. Too many of his shots are going in."
        elif "spot" in why:
            last = "Yes, as long as he stays on this line and in this system."
        elif why:
            last = "Yes, as long as he keeps his power-play minutes."
        else:
            last = "Nothing says it has to stop."
    pace = _n(st.get("pace"), 1.0)
    title = "Career year" if st.get("big") else "This season" if st["gp"] < MIN_GP else "Off year" if pace <= 0.62 and st["gp"] >= MIN_GP else "Normal year"
    return {"now": {"title": title, "tone": "good" if st.get("big") else "bad" if title == "Off year" else "mid", "gp": st["gp"], "g": st["g"], "pts": st["pts"],
                    "pace": round((pace - 1) * 100), "rows": rows, "last": last, "early": st["gp"] < MIN_GP}, "past": past}


def player_life(session: Any, player_id: str) -> Dict[str, Any]:
    """Everything the player file shows about his life: storyline, mood, career year, past chapters."""
    from app.sim_engine.franchise.storyline_engine import player_emotion
    from services import life_stories as L
    from services.legacy_careers import career
    from services.life_wants import _story_row

    pid, lst = str(player_id), L._state(session)
    p, team = L._where(session).get(pid, (None, None))
    if p is None:       # on the market in July
        league = _d()._league(session)
        for name in ("free_agents", "ufa_pool", "overseas_free_agents"):
            p = p or next((x for x in list(getattr(league, name, None) or []) if _d()._pid(x) == pid), None)
    today = int(lst.get("day") or 0)
    live = lst["active"].get(pid)
    wish = (lst["wants"].get(pid) or {})
    out: Dict[str, Any] = {"found": p is not None, "story": _story_row(live, today) if live else None, "career": career(session, pid),
                           "want": (wish.get("want") or {}).get("text") or "", "fear": (wish.get("fear") or {}).get("text") or "",
                           "mood": None, "year": None}
    if p is not None:
        m = player_emotion(session, pid)
        out["mood"] = {"word": m["feeling"], "tone": m["tone"], "why": m["why"][:2]}
        out["year"] = view(session, p, team)
    return out
