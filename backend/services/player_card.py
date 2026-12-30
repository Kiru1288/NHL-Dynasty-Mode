"""The player card: what a man is worth from what he does on the ice, next to others at his position, and what he is paid.

Every part of his game is measured in goals against the average forward, defenceman or goalie. The parts add up to wins
above a call-up over 82 games, split into attack and defence. Up to three seasons count, the newest most.

Attack and defence at even strength come from ``player_drive``: what a man adds after his linemates and the lines he faced are taken out.
How hard each part is pulled to the average was measured on two played seasons: hours x (1 - r) / r, with r how well one half of a season
tells the other. Finishing (r 0.1) is nearly all luck and hardly counts; chances (0.8) and faceoffs (0.96) are nearly all skill.
The overall rating is never read, so the card can disagree with it. That is the point of it.

``session.card_book`` {year: {pid: line}} keeps the last three finished seasons.

Environment: linemates and opponents are out of the even-strength numbers, and points made beside good linemates are marked down (``env``).
Role: a call-up can fill a fourth line but not a top pair, so what a man is worth just by doing his job grows with the job (``_role``).
"""
from __future__ import annotations

import bisect
import logging
from typing import Any, Dict, List, Optional, Tuple

_log = logging.getLogger(__name__)

KEEP = ("gp", "g", "a", "primary_assists", "ixg", "pim", "blk", "toi_sec", "pp_toi_sec", "pk_toi_sec", "ppg", "ppa", "xgf", "xga",
        "fow", "fol", "ca", "pk_saved", "on_off", "on_def", "foes", "mates", "ev", "xa", "cf", "sog", "hit", "gf_on", "ga_on", "shots_against", "ga", "goalie_xga", "w", "so", "qs")
WEIGHTS = (1.0, 0.6, 0.35)          # this season, last season, the one before
GOALS_PER_WIN = 6.0
GAMES = 82
WORD = {"F": "forwards", "D": "defencemen", "G": "goalies"}
ONE = {"F": "forward", "D": "defenceman", "G": "goalie"}

# key: label, what it says in plain words, hours of average play mixed in so ten lucky games do not make a star
PARTS: Dict[str, Tuple[str, str, float]] = {
    "off": ("EV-Offence", "Chances he adds at even strength, his linemates and opponents taken out", 3.0),
    "def": ("EV-Defence", "Chances he takes away at even strength, his linemates and opponents taken out", 3.0),
    "pp": ("Power-Play", "Goals and assists on the power play", 30.0),
    "pk": ("Penalty-Kill", "Goals his penalty kill saves with him on it", 22.0),
    "fin": ("Finishing", "Goals beyond what his chances are worth", 110.0),
    "disc": ("Discipline", "Stays out of the penalty box", 14.0),
    "fo": ("Faceoffs", "Faceoffs won", 1.0),
    "env": ("Environment", "Marked down for points made beside good linemates, up beside poor ones", 3.0),
    "save": ("Goals-Saved", "Goals stopped beyond what the shots were worth", 55.0),
}
PLAIN: Dict[str, Tuple[str, str]] = {
    "goals": ("Goals", "Goals an hour"), "setups": ("Passing", "Last passes before a goal, an hour"),
    "chances": ("Shot-Quality", "What his own shots are worth, an hour"), "blocks": ("Blocks", "Shots blocked an hour"),
    "ice": ("Minutes", "How much his coach plays him"), "foes": ("Competition", "How good the lines he faces are"),
    "mates": ("Teammates", "How good the men beside him are"),
    "sv": ("Save-Rate", "Share of shots stopped"), "qs": ("Quality-Starts", "Starts good enough to win"),
    "wins": ("Wins", "Share of his games won"), "so": ("Shutouts", "Share of his games without a goal against"),
    "load": ("Workload", "Share of the season he plays"),
}
TILES = {
    "F": ("off", "def", "pp", "pk", "fin", "fo", "goals", "setups", "chances", "disc", "foes", "mates"),
    "D": ("off", "def", "pp", "pk", "fin", "blocks", "goals", "setups", "chances", "disc", "foes", "mates"),
    "G": ("save", "sv", "qs", "wins", "so", "load"),
}
# hours of the average man mixed into the plain rates, measured the same way: (forwards, defencemen)
FLAT = ("foes", "mates", "sap")       # said, not judged: the company he keeps is neither his credit nor his fault
SHORT = {"off": "Chances he adds", "def": "Chances he takes away", "fin": "Goals beyond his chances", "save": "Beyond what the shots were worth"}
STEADY = {"goals": (15.0, 31.0), "setups": (11.0, 8.5), "chances": (2.0, 6.0), "blocks": (19.0, 9.0), "foes": (6.0, 6.0), "mates": (6.0, 6.0)}
SIDE = {"off": "att", "env": "att", "fin": "att", "pp": "att", "fo": "att", "def": "dfn", "pk": "dfn", "disc": "dfn"}
ATT = {"F": 0.6, "D": 0.4}     # the share of just being an NHL player that counts as attack
# the numbers behind the card: key, label, how it is written, is less better
NUMBERS = (
    ("on_off", "Attempts-Added", "+", False), ("on_def", "Attempts-Stopped", "+", False), ("xgf60", "Chances-For", "2", False),
    ("xga60", "Chances-Against", "2", True), ("xgp", "Chance-Share", "%", False), ("gfp", "Goal-Share", "%", False),
    ("p60", "Points", "2", False), ("goals", "Goals", "2", False), ("chances", "Expected-Goals", "2", False), ("setups", "First-Assists", "2", False),
    ("shots", "Shots", "1", False), ("shp", "Shooting", "%", False), ("pp60", "PP-Points", "1", False), ("fop", "Faceoffs", "%", False),
    ("blocks", "Blocks", "1", False), ("hits", "Hits", "1", False), ("pim60", "Penalties", "1", True), ("ice", "Ice-Time", "t", False),
    ("svp", "Save-Rate", "s", False), ("gaa", "Goals-Against", "2", True), ("saved", "Goals-Saved", "+2", False), ("qsp", "Quality-Starts", "%", False),
    ("wp", "Wins", "%", False), ("sap", "Shots-Faced", "1", False),
)
SPARE = {"F": 0.25, "D": 0.20, "G": 0.16}    # goals an hour an average man is worth over a call-up


def group(pos: Any) -> str:
    p = str(pos or "").upper()
    return "G" if p.startswith("G") else "D" if p in ("D", "LD", "RD") else "F"


def _n(d: Dict[str, Any], k: str) -> float:
    try:
        return float(d.get(k) or 0)
    except (TypeError, ValueError):
        return 0.0


def _year(s: Any) -> int:
    return int(getattr(s, "season_calendar_year", 0) or 0)


def label(y: int) -> str:
    return f"{y}-{str(y + 1)[-2:]}"


# ------------------------------------------------------------------ season lines
def _pk_saved(s: Any, year: int) -> Dict[str, float]:
    """Goals each man's penalty kill saved: every game's kills, shared by how much of them he played."""
    from app.sim_engine.franchise.serialization import _BOX_IDX

    games = ((((getattr(s, "box_score_book", None) or {}).get("seasons") or {}).get(str(year)) or {}).get("games") or {}).values()
    at, seen, goals, secs = _BOX_IDX["pk_toi_sec"], [], 0.0, 0.0
    for g in games:
        if not isinstance(g, dict) or str(g.get("scope") or "regular_season") != "regular_season":
            continue
        pp, ids = g.get("pp"), (str(g.get("home_id") or g.get("home") or ""), str(g.get("away_id") or g.get("away") or ""))
        if not pp:
            continue
        club: Dict[str, List[Tuple[str, float]]] = {}
        for pid, row in (g.get("lines") or {}).items():
            if row and len(row) > at and row[at]:
                club.setdefault(str(row[0]), []).append((pid, float(row[at])))
        for i, tid in enumerate(ids):
            men = club.get(tid) or []
            t = sum(x for _, x in men) / 4.0
            if t < 20:
                continue
            against = float((pp[1 - i] or [0])[0] or 0)
            seen.append((men, t, against))
            goals, secs = goals + against, secs + t
    rate, out = goals / secs if secs else 0.0, {}
    for men, t, against in seen:
        for pid, x in men:
            out[pid] = out.get(pid, 0.0) + (rate * t - against) * min(1.0, x / t)
    return out


def _drive(s: Any, year: int, pos: Dict[str, str]) -> Dict[str, Dict[str, float]]:
    """player_drive for one season. Solving a full season takes over a second, so it is only done again when 3% more games are in."""
    from services import player_drive

    games = (((getattr(s, "box_score_book", None) or {}).get("seasons") or {}).get(str(year)) or {}).get("games") or {}
    held = getattr(s, "_cached_card_drive", None)
    if not isinstance(held, dict):
        held = s._cached_card_drive = {}
    n, old = len(games), held.get(year)
    if old and old[0] <= n <= old[0] * 1.03:
        return old[1]
    try:
        out = player_drive.solve(games.values(), pos)
    except Exception:
        _log.exception("on-ice ratings failed")
        out = {}
    held[year] = (n, out)
    return out


def _live(s: Any) -> Dict[str, Dict[str, Any]]:
    from services import player_file as PF

    y = _year(s)
    box = PF.season_lines(s, y)
    try:
        pk = _pk_saved(s, y)
    except Exception:
        _log.exception("penalty kill shares failed")
        pk = {}
    stats = getattr(s, "player_season_stats", None) or {}
    drive = _drive(s, y, {str(k): group(r.get("position")) for k, r in stats.items() if isinstance(r, dict)})
    out = {}
    for pid, r in stats.items():
        if not isinstance(r, dict) or _n(r, "gp") <= 0 or _n(r, "toi_sec") <= 0:
            continue
        b = box.get(str(pid)) or {}
        d = {k: _n(r, k) or _n(b, k) for k in KEEP}
        d["pk_saved"] = pk.get(str(pid), 0.0)
        d.update(drive.get(str(pid)) or {})
        d.update(pos=str(r.get("position") or b.get("pos") or "").upper(), tid=str(r.get("team_id") or ""))
        out[str(pid)] = d
    return out


def _past(s: Any, y: int) -> Dict[str, Dict[str, Any]]:
    kept = (getattr(s, "card_book", None) or {}).get(str(y))
    if kept:
        return kept
    # A season finished before the cards existed: the box scores, and the on-ice numbers Moneyball kept.
    from services import player_file as PF

    extra = ((getattr(s, "moneyball", None) or {}).get("book") or {}).get(str(y)) or {}
    lines = PF.season_lines(s, y)
    drive = _drive(s, y, {pid: group(b.get("pos")) for pid, b in lines.items() if b.get("pos")})
    out = {}
    for pid, b in lines.items():
        if _n(b, "toi_sec") <= 0:
            continue
        x = extra.get(pid) or {}
        d = {k: _n(b, k) or _n(x, k) for k in KEEP}
        d.update(drive.get(pid) or {})
        d.update(pos=str(b.get("pos") or "").upper(), tid=str((b.get("teams") or [""])[-1]))
        out[pid] = d
    return out


def close_season(s: Any, year: int) -> None:
    """Called when the season's ledger is archived, before it is wiped."""
    rows = _live(s)
    if not rows:
        return
    book = getattr(s, "card_book", None)
    if not isinstance(book, dict):
        book = s.card_book = {}
    book[str(year)] = {pid: {k: (round(v, 2) if isinstance(v, float) else v) for k, v in d.items() if v} for pid, d in rows.items()}
    for old in sorted(book, key=int)[:-3]:
        del book[old]


# ------------------------------------------------------------------ one season in goals
def _made(d: Dict[str, Any]) -> float:
    """Goals he had a hand in at even strength: his own chances and his first assists."""
    ev, pp, pk = _even(d), _n(d, "pp_toi_sec") / 3600, _n(d, "pk_toi_sec") / 3600
    own = _n(d, "ixg") * ev / max(0.01, ev + 2.0 * pp + 0.5 * pk)
    even = 1 - min(1.0, _n(d, "ppa") / max(1.0, _n(d, "a")))
    # expected first assists say more than counted ones; a season from before they were kept has only the count
    passes = 0.5 * _n(d, "primary_assists") + 0.9 * _n(d, "xa") if _n(d, "xa") else _n(d, "primary_assists")
    return 0.55 * own + 0.55 * passes * even


def _even(d: Dict[str, Any]) -> float:
    return max(0.01, (_n(d, "toi_sec") - _n(d, "pp_toi_sec") - _n(d, "pk_toi_sec")) / 3600)


def _ride(men: List[Dict[str, Any]]) -> Tuple[float, float]:
    """How much more a man makes an hour for each attempt an hour his linemates are better. Half of it: good men also get good linemates."""
    if len(men) < 30:
        return 0.0, 0.0
    H = sum(_even(d) for d in men)
    x, y = sum(_n(d, "mates") * _even(d) for d in men) / H, sum(_made(d) for d in men) / H
    over = sum(_even(d) * (_n(d, "mates") - x) ** 2 for d in men)
    slope = sum((_n(d, "mates") - x) * (_made(d) - y * _even(d)) for d in men) / over if over else 0.0
    return max(0.0, slope) / 2, x


def _jobs(rows: Dict[str, Dict[str, Any]]) -> Dict[str, Tuple[str, float]]:
    """{pid: (his job in words, how big it is next to the average job at his position)}, read from how his coach uses him."""
    clubs: Dict[Tuple[str, str], List[Tuple[float, str]]] = {}
    for pid, d in rows.items():
        g, gp = group(d.get("pos")), max(1.0, _n(d, "gp"))
        size = _n(d, "gp") if g == "G" else _n(d, "toi_sec") / gp
        clubs.setdefault((str(d.get("tid") or ""), g), []).append((size, pid))
    most = max((_n(d, "gp") for d in rows.values()), default=1) or 1
    mean = {}
    for g in ("F", "D"):
        L = [d for d in rows.values() if group(d.get("pos")) == g]
        mean[g] = max(1.0, sum(_n(d, "toi_sec") for d in L) / max(1.0, sum(_n(d, "gp") for d in L)))
    out: Dict[str, Tuple[str, float]] = {}
    for (_, g), L in clubs.items():
        n = 0
        for size, pid in sorted(L, reverse=True):
            d = rows[pid]
            gp = max(1.0, _n(d, "gp"))
            if g == "G":
                out[pid] = ("Starter" if n == 0 else "Backup", 1.0)
                n += 1
                continue
            slot = ("First line", "Second line", "Third line", "Fourth line")[min(3, n // 3)] if g == "F" else ("First pair", "Second pair", "Third pair")[min(2, n // 2)]
            if gp >= 0.3 * most:        # a man up for a week does not push the others down a line
                n += 1
            words = [slot] + [w for w, k in (("power play", "pp_toi_sec"), ("penalty kill", "pk_toi_sec")) if _n(d, k) / gp >= 60]
            # a minute a man short is the hardest to hand to a call-up, so it counts double
            out[pid] = (", ".join(words), max(0.5, min(1.5, (size + _n(d, "pk_toi_sec") / gp) / (mean[g] * 1.06))))
    return out


def _season(rows: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Each man's season: hours, his parts in goals against the average at his position, and the plain rates."""
    by: Dict[str, List[Dict[str, Any]]] = {}
    club = {str(d.get("tid") or "") for d in rows.values() if group(d.get("pos")) != "G" and _n(d, "ev") > 0}
    for d in rows.values():
        g = group(d.get("pos"))
        by.setdefault(g, []).append(d)
    avg: Dict[str, Dict[str, float]] = {}
    for g, L in by.items():
        t = lambda f: sum(f(d) for d in L)  # noqa: E731
        h = max(0.01, t(lambda d: _n(d, "toi_sec")) / 3600)
        avg[g] = {"made": t(_made) / max(0.01, t(_even)), 
                  "pp": t(lambda d: _n(d, "ppg") + 0.8 * _n(d, "ppa")) / max(0.01, t(lambda d: _n(d, "pp_toi_sec")) / 3600),
                  "pim": t(lambda d: _n(d, "pim")) / h, "fin": t(lambda d: _n(d, "g") - _n(d, "ixg")) / h,
                  "sv": 1 - t(lambda d: _n(d, "ga")) / max(1.0, t(lambda d: _n(d, "shots_against")))}
    # what one shot attempt is worth, and how much better or worse than that each club's opponents get
    att = {t: [0.0, 0.0] for t in club}
    for d in rows.values():
        if _n(d, "ev") > 0 and str(d.get("tid") or "") in att:
            c = att[str(d.get("tid") or "")]
            c[0] += _n(d, "xga")
            c[1] += _n(d, "ca") or _n(d, "cf")
    lgx, lga = sum(c[0] for c in att.values()), sum(c[1] for c in att.values())
    worth = min(0.08, max(0.03, lgx / lga)) if lga else 0.05
    ride = {g: _ride([d for d in L if _n(d, "ev") > 5]) for g, L in by.items() if g != "G"}
    jobs = _jobs(rows)
    most = max((_n(d, "gp") for d in rows.values()), default=1) or 1
    out = {}
    for pid, d in rows.items():
        g, h, gp = group(d.get("pos")), _n(d, "toi_sec") / 3600, max(1.0, _n(d, "gp"))
        A = avg[g]
        if g == "G":
            sa, ga = _n(d, "shots_against"), _n(d, "ga")
            if sa <= 0:
                continue
            want = _n(d, "goalie_xga") or sa * (1 - A["sv"])
            parts = {"save": 0.85 * (want - ga)}
            plain = {"sv": (sa - ga) / sa, "qs": _n(d, "qs") / gp, "wins": _n(d, "w") / gp, "so": _n(d, "so") / gp, "load": gp / most}
        else:
            ev, pp, pk = _even(d), _n(d, "pp_toi_sec") / 3600, _n(d, "pk_toi_sec") / 3600
            parts = {"off": 0.75 * (_made(d) - A["made"] * ev), "def": 0.0, "fin": 0.7 * (_n(d, "g") - _n(d, "ixg") - A["fin"] * h),
                     "disc": -0.085 * (_n(d, "pim") - A["pim"] * h), "pp": 0.55 * (_n(d, "ppg") + 0.8 * _n(d, "ppa") - A["pp"] * pp),
                     "pk": 0.3 * _n(d, "pk_saved")}
            if _n(d, "ev") > 0:
                parts["off"] += 0.7 * _n(d, "on_off") * _n(d, "ev") * worth
                parts["def"] = _n(d, "on_def") * _n(d, "ev") * worth
                c = att.get(str(d.get("tid") or ""))
                if c and c[1] > 0 and lga:
                    # how good the chances against are is a job for all five, defencemen first
                    parts["def"] -= (0.32 if g == "D" else 0.12) * (c[0] / c[1] - lgx / lga) * _n(d, "ca")
            parts["env"] = -0.75 * ride[g][0] * (_n(d, "mates") - ride[g][1]) * ev if _n(d, "ev") > 0 else 0.0
            if g == "F":
                parts["fo"] = 0.012 * (_n(d, "fow") - _n(d, "fol"))
            plain = {"goals": _n(d, "g") / h, "setups": _n(d, "primary_assists") / h, "chances": _n(d, "ixg") / h, "blocks": _n(d, "blk") / h,
                     "ice": h * 60 / gp, "foes": _n(d, "foes"), "mates": _n(d, "mates")}
            if _n(d, "ev") <= 0:
                plain["no_def"] = plain["no_foes"] = plain["no_mates"] = 1.0
            if (_n(d, "fow") + _n(d, "fol")) / gp < 3:
                plain["no_fo"] = 1.0
            if pp * 3600 / gp < 25:
                plain["no_pp"] = 1.0
            if pk * 3600 / gp < 25:
                plain["no_pk"] = 1.0
        out[pid] = {"g": g, "h": h, "gp": gp, "most": most, "parts": parts, "plain": plain, "raw": d, "job": jobs.get(pid)}
    return out


def _numbers(d: Dict[str, float], g: str, gp: float) -> Dict[str, float]:
    """The plain numbers behind the card, an hour of ice time unless they say otherwise. Only what he has."""
    h = d["toi_sec"] / 3600
    if h <= 0:
        return {}
    if g == "G":
        sa = d["shots_against"]
        out = {"gaa": d["ga"] / h, "wp": 100 * d["w"] / gp, "sap": sa / h}
        if d["qs"]:
            out["qsp"] = 100 * d["qs"] / gp
        if sa:
            out["svp"] = 1 - d["ga"] / sa
        return out
    out = {"p60": (d["g"] + d["a"]) / h, "goals": d["g"] / h, "setups": d["primary_assists"] / h, "blocks": d["blk"] / h, "pim60": d["pim"] / h, "ice": h * 60 / gp}
    for k, a in (("chances", "ixg"), ("shots", "sog"), ("hits", "hit")):
        if d[a]:
            out[k] = d[a] / h
    if d["sog"] >= 20:
        out["shp"] = 100 * d["g"] / d["sog"]
    if d["ev"]:
        out.update(on_off=d["on_off"], on_def=d["on_def"], xgf60=d["xgf"] / d["ev"], xga60=d["xga"] / d["ev"])
    if d["xgf"] + d["xga"]:
        out["xgp"] = 100 * d["xgf"] / (d["xgf"] + d["xga"])
    if d["gf_on"] + d["ga_on"] >= 10:
        out["gfp"] = 100 * d["gf_on"] / (d["gf_on"] + d["ga_on"])
    if d["pp_toi_sec"] / gp >= 25:
        out["pp60"] = (d["ppg"] + d["ppa"]) * 3600 / d["pp_toi_sec"]
    if d["fow"] + d["fol"] >= 50:
        out["fop"] = 100 * d["fow"] / (d["fow"] + d["fol"])
    return out


def _blend(seasons: List[Optional[Dict[str, Any]]], avg_plain: Dict[str, Dict[str, float]]) -> Dict[str, Any]:
    """Several seasons as one man: rates weighted by season and hours, pulled to the average when he has played little."""
    have = [(w, x) for w, x in zip(WEIGHTS, seasons) if x]
    g = have[0][1]["g"]
    have = [(w, x) for w, x in have if (x["g"] == "G") == (g == "G")]
    h, gp = sum(w * x["h"] for w, x in have), sum(w * x["gp"] for w, x in have)
    rate = {k: sum(w * x["parts"].get(k, 0.0) for w, x in have) / (h + PARTS[k][2]) for k in have[0][1]["parts"]}
    if g == "G":
        hours = 62 * min(1.0, GAMES / 62 * sum(w * x["gp"] / x["most"] for w, x in have) / sum(w for w, _ in have))
    else:
        hours = h / gp * GAMES
    plain = {}
    for k in have[0][1]["plain"]:
        if k.startswith("no_"):
            plain[k] = 1.0
        elif k in ("ice", "load"):
            plain[k] = sum(w * x["h"] * x["plain"].get(k, 0.0) for w, x in have) / h
        else:
            pull = 20.0 if g == "G" else STEADY[k][g == "D"]
            plain[k] = (sum(w * x["h"] * x["plain"].get(k, 0.0) for w, x in have) + pull * avg_plain[g].get(k, 0.0)) / (h + pull)
    parts = {k: r * hours for k, r in rate.items()}
    size = sum(w * x["gp"] * x["job"][1] for w, x in have) / gp
    spare = SPARE[g] * hours * size
    # an old season may lack shots or on-ice numbers; it then sits out of the plain numbers instead of bending them
    whole = [(w, x) for w, x in have if g == "G" or (_n(x["raw"], "xgf") > 0 and _n(x["raw"], "ev") > 0 and (_n(x["raw"], "sog") > 0 or x["h"] < 3))] or have[:1]
    raw = {k: sum(w * _n(x["raw"], k) for w, x in whole) for k in KEEP}
    for k in ("on_off", "on_def"):
        ev = [(w * _n(x["raw"], "ev"), _n(x["raw"], k)) for w, x in whole]
        raw[k] = sum(a * b for a, b in ev) / (sum(a for a, _ in ev) or 1.0)
    att = sum(v for k, v in parts.items() if SIDE.get(k) == "att") + ATT.get(g, 0) * spare
    dfn = sum(v for k, v in parts.items() if SIDE.get(k) == "dfn") + (1 - ATT.get(g, 0)) * spare
    nums = _numbers(raw, g, raw["gp"])
    shots = [(w, x["raw"]) for w, x in have if _n(x["raw"], "goalie_xga") > 0]
    if g == "G" and shots:
        nums["saved"] = sum(w * (_n(d, "goalie_xga") - _n(d, "ga")) for w, d in shots) / sum(w * _n(d, "gp") for w, d in shots)
    return {"nums": nums, "att": att / GOALS_PER_WIN, "dfn": dfn / GOALS_PER_WIN, "g": g, "rate": rate, "parts": parts, "plain": plain, "spare": spare, "raw_mates": have[0][1]["raw"].get("mates", 0.0), "job": have[0][1]["job"][0], "gp": sum(x["gp"] for _, x in have), "seasons": len(have),
            "war": (sum(parts.values()) + spare) / GOALS_PER_WIN}


def _pct(pool: List[float], v: float) -> int:
    lo, hi = bisect.bisect_left(pool, v), bisect.bisect_right(pool, v)
    return max(1, min(99, round(100.0 * (lo + 0.5 * (hi - lo)) / len(pool))))


def _view(years: List[Dict[str, Dict[str, Any]]]) -> Dict[str, Dict[str, Any]]:
    """Every man over the given seasons (newest first) with his percentiles at his position."""
    avg: Dict[str, Dict[str, float]] = {}
    for g in WORD:
        L = [x for x in years[0].values() if x["g"] == g]
        H = sum(x["h"] for x in L) or 1.0
        avg[g] = {k: sum(x["plain"].get(k, 0.0) * x["h"] for x in L) / H for k in PLAIN}
    men = {pid: _blend([y.get(pid) for y in years], avg) for pid in years[0]}
    for g in WORD:
        # the yardstick is men who really play; everybody is held against it
        need = 0.25 * max((x["gp"] for x in years[0].values() if x["g"] == g), default=0)
        reg = [m for pid, m in men.items() if m["g"] == g and years[0][pid]["gp"] >= max(3.0, need)]
        if len(reg) < 12:
            continue
        val = lambda m, k: m["rate"].get(k, 0.0) if k in PARTS else m["plain"].get(k, 0.0)  # noqa: E731
        skip = lambda m, k: bool(m["plain"].get(f"no_{k}"))  # noqa: E731
        pools = {k: sorted(val(m, k) for m in reg if not skip(m, k)) for k in TILES[g]}
        wins = sorted(m["war"] for m in reg)
        ends = {k: sorted(m[k] for m in reg) for k in ("att", "dfn")}
        nums = {k: sorted(m["nums"][k] for m in reg if k in m["nums"]) for k, *_ in NUMBERS}
        mean = {k: sum(v) / len(v) for k, v in nums.items() if len(v) >= 12}
        for pid, m in men.items():
            if m["g"] != g:
                continue
            m["pct"] = {k: None if skip(m, k) or len(pools[k]) < 12 else _pct(pools[k], val(m, k)) for k in TILES[g]}
            m["ends"] = {k: _pct(ends[k], m[k]) for k in ends}
            m["lines"] = [{"flat": k in FLAT, "key": k, "label": name, "as": how, "value": round(m["nums"][k], 3), "avg": round(mean[k], 3),
                           "pct": 100 - _pct(nums[k], m["nums"][k]) if less else _pct(nums[k], m["nums"][k])}
                          for k, name, how, less in NUMBERS if k in m["nums"] and k in mean]
            m["top"], m["peers"], m["short"] = _pct(wins, m["war"]), len(reg), years[0][pid]["gp"] < max(3.0, need)
    return {pid: m for pid, m in men.items() if "top" in m}


# ------------------------------------------------------------------ the money
def pay(p: Any) -> Tuple[float, bool]:
    """What he is paid a year in millions, and whether it is an entry deal. Small deals are free against the cap here, not free."""
    from services import contract_economy as ce

    c = ce.normalize_contract_dict(getattr(p, "contract", None) or {}) or {}
    try:
        entry = bool(ce.has_true_elc_contract(p))
    except Exception:
        entry = "ELC" in str(c.get("type") or c.get("contract_type") or "").upper()
    paid = max(float(ce.player_cap_hit_millions(p) or 0), float(c.get("aav_m") or 0))
    # real rookie deals came into the game as plain ones: nobody of 23 or under earns this little on anything else
    entry = entry or (0 < paid <= 3.8 and 0 < int(ce._player_age(p) or 0) <= 23)
    return round(paid, 3), entry


def _money(s: Any, men: Dict[str, Dict[str, Any]]) -> None:
    """A win costs what the league pays for one: all the real contracts, shared out over the wins they buy. Clubs pay a little less for
    each extra win from the same man, so the curve bends."""
    from services.contract_economy import LEAGUE_MINIMUM_AAV_M as LOW, _max_contract_m

    lg, deals = s.sim.league, {}
    for t in lg.teams:
        for p in list(getattr(t, "roster", None) or []):
            pid = str(getattr(p, "id", ""))
            if pid in men:
                deals[pid] = pay(p)
    real = [(men[k]["war"], paid) for k, (paid, entry) in deals.items() if not entry and paid > 0 and not men[k]["short"]]
    bend = lambda w: max(0.0, w) ** 0.8  # noqa: E731
    wins = sum(bend(w) for w, _ in real)
    price = max(0.5, sum(max(0.0, m - LOW) for _, m in real) / wins) if wins else 2.0
    top = float(_max_contract_m(lg))
    for pid, m in men.items():
        m["worth"] = round(min(top, LOW + bend(m["war"]) * price), 2)
        if pid in deals:
            m["paid"], m["entry"] = deals[pid]
            m["extra"] = round(m["worth"] - m["paid"], 2)


# ------------------------------------------------------------------ read by the screens
def _all(s: Any) -> Dict[str, Any]:
    from services import player_file as PF

    stamp = (_year(s), int(getattr(s, "_stats_revision", 0) or 0), int(getattr(s, "calendar_cursor", 0) or 0), str(getattr(s, "offseason_stage", "") or ""))
    old = getattr(s, "_cached_player_cards", None)
    if isinstance(old, dict) and old.get("stamp") == stamp:
        return old
    now = _year(s)
    book = set(getattr(s, "card_book", None) or {}) | {str(y) for y in PF.years(s)}
    years = [now] + sorted((int(y) for y in book if str(y).isdigit() and int(y) < now), reverse=True)
    rows = []
    for y in years:
        L = _live(s) if y == now else _past(s, y)
        if L:
            rows.append((y, _season(L)))
        if len(rows) == 4:
            break
    out: Dict[str, Any] = {"stamp": stamp, "years": [y for y, _ in rows], "now": {}, "avg": {}, "past": {}}
    if rows:
        out["now"] = _view([rows[0][1]])
        # a week into October the old seasons still speak for a man, but he must be in this year's ledger to have a card
        out["avg"] = _view([x for _, x in rows[:3]])
        out["past"] = {y: _view([x]) for y, x in rows[1:]}
        for v in ("now", "avg"):
            _money(s, out[v])
    s._cached_player_cards = out
    return out


def card(s: Any, player_id: Any) -> Dict[str, Any]:
    from services import player_file as PF

    D, pid = _all(s), PF._resolve(s, player_id)
    if pid not in D["avg"]:
        return {"found": False, "why": "No card yet. He needs NHL games first."}
    out: Dict[str, Any] = {"found": True, "views": {}}
    for v in ("avg", "now"):
        m = D[v].get(pid)
        if not m:
            continue
        g = m["g"]
        keys = [k for k in PARTS if k in m["parts"]]
        out["views"][v] = {
            "top": m["top"], "wins": round(m["war"], 1), "worth": m["worth"], "paid": m.get("paid"), "extra": m.get("extra"), "entry": bool(m.get("entry")),
            "word": WORD[g], "one": ONE[g], "peers": m["peers"], "gp": int(m["gp"]), "seasons": m["seasons"], "short": m["short"],
            "ends": [] if g == "G" else [{"key": k, "label": n, "wins": round(m[k], 1), "pct": m["ends"][k]} for k, n in (("att", "Offence"), ("dfn", "Defence"))],
            "job": m["job"], "numbers": m["lines"], "tiles": [{"key": k, "label": (PARTS.get(k) or PLAIN.get(k))[0], "what": (PARTS.get(k) or PLAIN.get(k))[1], "pct": m["pct"][k], "flat": k in FLAT} for k in TILES[g]],
            "sum": sorted(({"key": k, "label": PARTS[k][0], "short": (("Good teammates, taken off" if m["parts"][k] < 0 else "Weaker teammates, given back") if k == "env" else SHORT.get(k, "")), "goals": round(m["parts"][k], 1)} for k in keys if not m["plain"].get(f"no_{k}")), key=lambda x: -x["goals"])
            + [{"key": "spare", "label": "Role", "short": m["job"], "goals": round(m["spare"], 1)}],
        }
    hist = []
    for y in reversed(D["years"]):
        m = (D["now"] if y == D["years"][0] else D["past"].get(y) or {}).get(pid)
        if m:
            hist.append({"label": label(y), "top": m["top"], "off": m["ends"]["att"] if m["g"] != "G" else None, "def": m["ends"]["dfn"] if m["g"] != "G" else None})
    out["history"] = hist
    return out


BOARDS = (
    ("card_value", "Best value", "Plays like a bigger contract than he has. Entry deals have their own list."),
    ("card_best", "Best cards", "Most wins above a call-up over 82 games."),
    ("card_worst", "Worst value", "Paid far more than his play is worth."),
    ("card_entry", "Best entry deals", "Young men on their first contract, by what their play is worth."),
    ("card_gems", "Hidden gems", "His card is far better than his overall says."),
    ("card_names", "Living off his name", "His overall is far better than his card says."),
    ("card_rising", "Rising", "Biggest jump at his position since last season."),
    ("card_att", "Offence", "Most wins from offence: chances, finishing, power play and faceoffs."),
    ("card_dfn", "Defence", "Most wins from defence: chances taken away, penalty kill and discipline."),
    ("card_pp", "Power play", "Best with the extra man."),
    ("card_pk", "Penalty kill", "Best a man short."),
    ("card_fin", "Finishers", "Score more than their chances are worth."),
)


def _m(v: float) -> str:
    return f"${abs(v):.{1 if abs(v) >= 1 else 2}f}M"


def boards(s: Any, team_id: Optional[str] = None, pos: str = "") -> Dict[str, Any]:
    """The card rankings on Hot or Not: the whole league or one club, every position or one."""
    from services import player_rankings as PR

    D, pos = _all(s), pos if pos in WORD else ""
    men = [(p, t, D["avg"][pid]) for p, t in PR._nhl_players(s) for pid in [str(getattr(p, "id", ""))] if pid in D["avg"] and not D["avg"][pid]["short"]]
    ovr: Dict[str, List[float]] = {}
    for p, _, m in men:
        ovr.setdefault(m["g"], []).append(PR._ovr(p))
    for v in ovr.values():
        v.sort()
    last = D["past"].get(D["years"][1]) if len(D["years"]) > 1 else {}

    def why(m: Dict[str, Any]) -> str:
        if "paid" not in m:
            return f"Worth {_m(m['worth'])}"
        return f"Worth {_m(m['worth'])}, paid {_m(m['paid'])}" + (" on his entry deal" if m["entry"] else "")

    def score(key: str, p: Any, m: Dict[str, Any]) -> Optional[Tuple[float, str, str]]:
        better = f"Better than {m['top']}% of {WORD[m['g']]}"
        if key == "card_best":
            return m["war"], f"{m['war']:.1f} wins", f"{better}. {why(m)}"
        if key in ("card_value", "card_worst"):
            up = m.get("extra", 0.0) if key == "card_value" else -m.get("extra", 0.0)
            return None if m.get("entry") or up < 0.5 else (up, f"{'+' if key == 'card_value' else '-'}{_m(up)}", f"{why(m)}. {better}")
        if key == "card_entry":
            return (m["worth"], _m(m["worth"]), f"{better}. {m['war']:.1f} wins") if m.get("entry") else None
        if key in ("card_gems", "card_names"):
            gap = m["top"] - _pct(ovr[m["g"]], PR._ovr(p))
            gap = gap if key == "card_gems" else -gap
            return None if gap < 15 or (key == "card_gems" and m["top"] < 50) or (key == "card_names" and m.get("paid", 0) < 2) else (float(gap), f"{m['top']}% card", f"{PR._ovr(p):.0f} overall is better than {_pct(ovr[m['g']], PR._ovr(p))}% of {WORD[m['g']]}. {why(m)}")
        pid = str(getattr(p, "id", ""))
        if key == "card_rising":
            a, b = (last or {}).get(pid), D["now"].get(pid)
            if not a or not b or a["short"] or b["short"] or b["top"] - a["top"] < 5:
                return None
            return float(b["top"] - a["top"]), f"+{b['top'] - a['top']}", f"Better than {a['top']}% of {WORD[m['g']]} last season, {b['top']}% now"
        k = key[5:]
        if m["g"] == "G":
            return None
        if k in ("att", "dfn"):
            return m[k], f"{m[k]:.1f} wins", f"Better than {m['ends'][k]}% of {WORD[m['g']]}. {why(m)}"
        if m["pct"].get(k) is None:
            return None
        return m["parts"][k], f"{m['parts'][k]:+.1f} goals", f"Better than {m['pct'][k]}% of {WORD[m['g']]}. {why(m)}"

    by = {id(p): m for p, _, m in men}
    pool = [(p, t) for p, t, m in men if (not team_id or t == str(team_id)) and (not pos or m["g"] == pos)]
    out = []
    for key, name, how in BOARDS:
        if pos == "G" and key[5:] in ("att", "dfn", "pp", "pk", "fin") or key == "card_rising" and not last:
            continue
        rows = PR._board(s, pool, lambda p, t, k=key: score(k, p, by[id(p)]))
        out.append({"key": key, "label": name, "method": how, "rows": rows, "source": "player cards", "empty_reason": None if rows else "Nobody fits this list."})
    seasons = [label(y) for y in D["years"][:3]]
    return {"cards": out, "scope": "team" if team_id else "league", "pos": pos, "stats_source": " and ".join(seasons[:2]) if len(seasons) < 3 else f"{seasons[2]} to {seasons[0]}",
            "ready": bool(men)}
