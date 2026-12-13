"""On-ice fit read for a forward line or defence pair (D9).

Separate from the personality/familiarity chemistry score: this answers "do these
players' games fit together?" from their real attribute groups, in words the GM can
act on, e.g. "Excellent — elite playmaker + elite shooter, compatible tempo".

Reads:
  playmaker (pm_ avg), shooter (off_ avg), defender (def_), physical (phy_),
  tempo (skg_ avg), puck need (high offence with low off-puck defence = needs the
  puck), usage tier (overall).
"""
from __future__ import annotations

from typing import Any, Dict, List

VERDICTS = ((80, "Excellent"), (66, "Good"), (52, "Fair"), (0, "Poor"))


def _avg(p: Any, prefix: str, default: float = 65.0) -> float:
    r = getattr(p, "ratings", None) or {}
    vals = []
    for k, v in r.items():
        if str(k).startswith(prefix):
            try:
                vals.append(float(v))
            except (TypeError, ValueError):
                continue
    return sum(vals) / len(vals) if vals else default


def _ovr(p: Any) -> float:
    for attr in ("overall", "ovr"):
        v = getattr(p, attr, None)
        try:
            v = v() if callable(v) else v
            f = float(v)
            return f * 99.0 if f <= 1.5 else f
        except (TypeError, ValueError):
            continue
    return 70.0


def _name(p: Any) -> str:
    ident = getattr(p, "identity", None)
    n = str(getattr(ident, "name", None) or getattr(p, "name", "") or "Player")
    return n.split()[-1] if n else "Player"


def _shoots(p: Any) -> str:
    for src in (getattr(p, "identity", None), p):
        v = getattr(src, "shoots", None) if src is not None else None
        if v is None:
            v = getattr(src, "handedness", None) if src is not None else None
        if v is not None:
            s = str(getattr(v, "value", v)).upper()
            if s.startswith("L"):
                return "L"
            if s.startswith("R"):
                return "R"
    return ""


_GROUP_PREFIXES = ("pm_", "off_", "def_", "phy_", "skg_")
_GROUP_CACHE: Dict[Any, tuple] = {}


def _group_avgs(p: Any) -> tuple:
    """pm/off/def/phy/skg averages in one pass over ratings (same values as five ``_avg`` calls).

    Cached on the ratings' exact contents, so any rating change recomputes.
    """
    r = getattr(p, "ratings", None) or {}
    try:
        key = (id(r), len(r), hash(tuple(r.items())))
    except TypeError:
        key = None
    if key is not None:
        hit = _GROUP_CACHE.get(key)
        if hit is not None:
            return hit
    sums = [0.0] * 5
    counts = [0] * 5
    for k, v in r.items():
        ks = str(k)
        for i, pre in enumerate(_GROUP_PREFIXES):
            if ks.startswith(pre):
                try:
                    sums[i] += float(v)
                    counts[i] += 1
                except (TypeError, ValueError):
                    pass
                break
    out = tuple((sums[i] / counts[i]) if counts[i] else 65.0 for i in range(5))
    if key is not None:
        if len(_GROUP_CACHE) > 40000:
            _GROUP_CACHE.clear()
        _GROUP_CACHE[key] = out
    return out


def profile(p: Any) -> Dict[str, Any]:
    pm, sh, df, ph, sk = _group_avgs(p)
    tags: List[str] = []
    if pm >= 80:
        tags.append("elite playmaker")
    elif pm >= 74 and pm >= sh + 3:
        tags.append("playmaker")
    if sh >= 80:
        tags.append("elite shooter")
    elif sh >= 74 and sh >= pm + 3:
        tags.append("shooter")
    if df >= 76:
        tags.append("defensive conscience")
    if ph >= 76:
        tags.append("physical presence")
    if sk >= 80:
        tags.append("burner")
    # A puck-dominant dual threat (passes AND shoots at a high level, little off-puck game).
    puck_need = (max(pm, sh) - df) if min(pm, sh) >= 76 else 0
    return {
        "name": _name(p), "pm": pm, "sh": sh, "df": df, "ph": ph, "sk": sk,
        "ovr": _ovr(p), "tags": tags, "needs_puck": puck_need >= 12,
        "shoots": _shoots(p),
    }


def _verdict(score: float) -> str:
    for cut, label in VERDICTS:
        if score >= cut:
            return label
    return "Poor"


# ---------------------------------------------------------------------------
# Ratings fit (Dec 2026): the core of chemistry. Reads seven rating groups,
# each player's strengths (his two best groups) and weakness (his worst),
# and asks whether linemates' games fit: a passer feeding a finisher, a
# strength covering a partner's weakness, nobody fighting for the puck,
# matching pace and tier, someone minding the defensive zone. Bonuses grow
# with how good the skill actually is, so an elite passer counts for more
# than a passable one. Labels (archetypes) are not read at all, except as a
# fallback for test stubs that carry no ratings.
# ---------------------------------------------------------------------------
GROUPS = ("pm", "off", "pc", "def", "skg", "phy", "iqm")
_GROUP_LABEL = {
    "pm": "passing", "off": "shooting", "pc": "puck skills", "def": "defence",
    "skg": "skating", "phy": "physical play", "iqm": "hockey sense",
}
_SKATER_GROUPS = ("pm", "off", "pc", "def", "skg", "phy")
_FULL_CACHE: Dict[Any, Dict[str, Any]] = {}
_PAIR_CACHE: Dict[Any, tuple] = {}

# Only used when a player has no ratings at all (unit-test stubs, broken rows).
_LABEL_SHAPE = {
    "playmaker": {"pm": 92, "off": 80, "pc": 88, "def": 76},
    "sniper": {"off": 92, "pm": 78, "pc": 86, "def": 74},
    "power_forward": {"phy": 90, "off": 86, "def": 78},
    "two_way": {"def": 88, "pm": 82, "off": 82},
    "grinder": {"phy": 88, "def": 84, "pm": 74, "off": 74},
    "puck_mover": {"pm": 88, "skg": 88, "def": 78},
    "offensive_defenseman": {"pm": 90, "off": 84, "skg": 86, "def": 76},
    "shutdown": {"def": 92, "phy": 86, "pm": 74},
    "defensive_defenseman": {"def": 90, "phy": 84, "pm": 74},
}
# Thresholds sit on the NHL scale (group averages run ~82, sd ~8):
# "good" ~ 88 (top third), "elite" ~ 94 (top tenth).
GOOD = 88.0
ELITE = 94.0
LEVEL = 84.0
NHL_MEAN = 83.0
# Half of each skill threshold follows the unit's own level, so a checking line can
# still click with each other while elite skill keeps counting for more.
LEVEL_FOLLOW = 0.75
# Spread: each term above is written in "points"; the pair score stretches them
# around 60 so a great fit and a bad one land far apart (Excellent vs Poor).
FIT_CENTER = 60.0
FIT_GAIN = 1.9


def _level_shift(*profiles: Dict[str, Any]) -> float:
    lvl = sum(p["mean"] for p in profiles) / max(1, len(profiles))
    return LEVEL_FOLLOW * (lvl - NHL_MEAN)


def _ratings_key(p: Any):
    """Cheap content key for a ratings dict: any rating change moves the sum.

    Hashing every (key, value) pair cost ~4us and runs several times per pair in
    the sim's hot path; the sum + size + identity is ~1us and changes with any edit."""
    r = getattr(p, "ratings", None) or {}
    try:
        return (id(r), len(r), sum(r.values()))
    except TypeError:
        try:
            return (id(r), len(r), sum(float(v) for v in r.values()))
        except (TypeError, ValueError):
            return None


def full_profile(p: Any) -> Dict[str, Any]:
    """Seven group averages, strengths, weakness and puck need for one player (cached)."""
    r = getattr(p, "ratings", None) or {}
    key = _ratings_key(p) if r else None
    if key is not None:
        hit = _FULL_CACHE.get(key)
        if hit is not None:
            return hit
    vals: Dict[str, List[float]] = {}
    for k, v in r.items():
        pre = str(k).split("_", 1)[0]
        if pre in GROUPS:
            try:
                vals.setdefault(pre, []).append(float(v))
            except (TypeError, ValueError):
                pass
    if vals:
        g = {k: (sum(vals[k]) / len(vals[k]) if vals.get(k) else 65.0) for k in GROUPS}
    else:
        style = ""
        prof = getattr(p, "chemistry_profile", None)
        if isinstance(prof, dict):
            style = str(prof.get("playstyle") or "")
        g = {k: 80.0 for k in GROUPS}
        g.update({k: float(v) for k, v in _LABEL_SHAPE.get(style, {}).items()})
    sk_mean = sum(g[k] for k in _SKATER_GROUPS) / len(_SKATER_GROUPS)
    ranked = sorted(_SKATER_GROUPS, key=lambda k: -g[k])
    out = {
        "g": g,
        "mean": sk_mean,
        "strong": tuple(k for k in ranked[:2] if g[k] >= sk_mean + 2),
        "weak": ranked[-1] if g[ranked[-1]] <= sk_mean - 3 else "",
        "needs_puck": min(g["pm"], g["off"]) >= GOOD and max(g["pm"], g["off"]) - g["def"] >= 10,
        "ovr": _ovr(p),
        "name": _name(p),
        "shoots": _shoots(p),
    }
    if key is not None:
        if len(_FULL_CACHE) > 40000:
            _FULL_CACHE.clear()
        _FULL_CACHE[key] = out
    return out


def _clampf(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


def _shared_terms(a: Dict[str, Any], b: Dict[str, Any], s: float, reasons: List[str], concerns: List[str], sh: float = 0.0) -> float:
    ga, gb = a["g"], b["g"]
    # A strength that covers the partner's weakness.
    for x, y in ((a, b), (b, a)):
        w = x["weak"]
        if w and y["g"][w] >= max(LEVEL + sh, y["mean"] + 2.0):
            s += 3.0 + _clampf((y["g"][w] - sh - GOOD) * 0.3, 0.0, 3.0)
            verb = "cover" if _GROUP_LABEL[w].endswith("skills") else "covers"
            reasons.append(f"{y['name']}'s {_GROUP_LABEL[w]} {verb} for {x['name']}")
    if a["weak"] and a["weak"] == b["weak"]:
        hit = 6.0 if a["weak"] == "def" else 3.0
        s -= hit
        concerns.append(f"{a['name']} and {b['name']} are both weak in {_GROUP_LABEL[a['weak']]}")
    dsk = abs(ga["skg"] - gb["skg"])
    if dsk <= 6:
        s += 4.0
        reasons.append("Same pace")
    elif dsk > 12:
        s -= min(9.0, (dsk - 12.0) * 0.9)
        slow = a if ga["skg"] < gb["skg"] else b
        concerns.append(f"Pace gap: {slow['name']} can't keep up")
    dov = abs(a["ovr"] - b["ovr"])
    if dov <= 5:
        s += 3.0
    elif dov > 10:
        s -= min(8.0, (dov - 10.0) * 0.8)
        low = a if a["ovr"] < b["ovr"] else b
        concerns.append(f"{low['name']} is a tier below")
    iq = (ga["iqm"] + gb["iqm"]) / 2.0 - sh
    s += _clampf((iq - 82.0) * 0.35, -5.0, 5.0)
    if iq >= 89:
        reasons.append("Two smart players who read each other")
    return s


def pair_fit(pa: Any, pb: Any, unit: str = "forward") -> tuple:
    """(score 0-100, reasons, concerns) for two players' games fitting together."""
    ka, kb = _ratings_key(pa), _ratings_key(pb)
    ck = (ka, kb, unit, id(pa), id(pb)) if ka is not None and kb is not None else None
    if ck is not None:
        hit = _PAIR_CACHE.get(ck)
        if hit is not None:
            return hit
    a, b = full_profile(pa), full_profile(pb)
    sh = _level_shift(a, b)
    # Thresholds below compare against these level-adjusted views.
    ga = {k: v - sh for k, v in a["g"].items()}
    gb = {k: v - sh for k, v in b["g"].items()}
    reasons: List[str] = []
    concerns: List[str] = []
    # Defence terms carry more structural upside (mover/stay, handedness), so the pair
    # starts lower to land on the same centre as a forward pair.
    s = 52.5 if unit == "defense" else 58.0
    if unit == "defense":
        lean_a, lean_b = ga["pm"] - ga["def"], gb["pm"] - gb["def"]
        mobile = max(ga["skg"], gb["skg"]) >= 86 or max(ga["pm"], gb["pm"]) >= 86
        stay = max(ga["def"], gb["def"]) >= GOOD
        if mobile and stay and abs(lean_a - lean_b) >= 6:
            mover, other = (a, b) if lean_a > lean_b else (b, a)
            s += 9.0 + _clampf((min(mover["g"]["pm"], other["g"]["def"]) - sh - 86.0) * 0.5, 0.0, 6.0)
            reasons.append(f"Puck mover ({mover['name']}) with a stay-at-home partner ({other['name']})")
        elif a["needs_puck"] and b["needs_puck"]:
            s -= 8.0
            concerns.append("Two rovers: rush chances against")
        mdf = max(ga["def"], gb["def"])
        if mdf < 80:
            s -= 8.0
            concerns.append("Neither is a reliable defender")
        s += _clampf(((ga["def"] + gb["def"]) / 2.0 - LEVEL) * 0.35, -6.0, 6.0)
        if a["shoots"] and b["shoots"]:
            if a["shoots"] != b["shoots"]:
                s += 4.0
                reasons.append("Left/right shot balance")
            else:
                s -= 3.0
                concerns.append("Same-side shots: one plays his off side")
        if max(ga["phy"], gb["phy"]) >= GOOD:
            s += 2.0
    else:
        feed_ab, feed_ba = min(ga["pm"], gb["off"]), min(gb["pm"], ga["off"])
        feed = max(feed_ab, feed_ba)
        s += _clampf((feed - LEVEL) * 0.9, -8.0, 12.0)
        if feed >= GOOD:
            passer, finisher = (a, b) if feed_ab >= feed_ba else (b, a)
            elite = feed >= ELITE
            reasons.append(f"{'Elite ' if elite else ''}{passer['name']} feeds {finisher['name']}")
        if a["needs_puck"] and b["needs_puck"]:
            s -= 9.0
            concerns.append(f"{a['name']} and {b['name']} both need the puck")
        s += _clampf((max(ga["def"], gb["def"]) - LEVEL) * 0.4, -5.0, 5.0)
        if max(ga["phy"], gb["phy"]) >= GOOD and max(ga["pm"], gb["pm"], ga["off"], gb["off"]) >= GOOD:
            s += 3.0
            reasons.append("Physical presence wins pucks for the skill")
    s = _shared_terms(a, b, s, reasons, concerns, sh)
    s = FIT_CENTER + FIT_GAIN * (s - FIT_CENTER)
    out = (int(round(_clampf(s, 10.0, 98.0))), reasons, concerns)
    if ck is not None:
        if len(_PAIR_CACHE) > 60000:
            _PAIR_CACHE.clear()
        _PAIR_CACHE[ck] = out
    return out


def unit_coverage(players: List[Any]) -> tuple:
    """Forward-line extras on top of the pair fits: does the trio cover every job?"""
    pr = [full_profile(p) for p in players if p is not None]
    if len(pr) < 3:
        return 0.0, [], []
    sh = _level_shift(*pr)
    g = [{k: v - sh for k, v in x["g"].items()} for x in pr]
    adj = 0.0
    reasons: List[str] = []
    concerns: List[str] = []
    jobs = (
        ("a passer", max(x["pm"] for x in g) >= GOOD),
        ("a finisher", max(x["off"] for x in g) >= GOOD),
        ("a defensive conscience", max(x["def"] for x in g) >= 86),
        ("a puck winner", max(x["phy"] for x in g) >= 86 or max(x["pc"] for x in g) >= 90),
    )
    covered = [name for name, ok in jobs if ok]
    adj += 2.0 * (len(covered) - 2)
    if len(covered) == 4:
        reasons.append("Covers every job: passer, finisher, defender, puck winner")
    if not jobs[2][1] and sum(x["def"] for x in g) / len(g) < 78:
        adj -= 5.0
        concerns.append("Nobody minds the defensive zone")
    if sum(1 for x in pr if x["needs_puck"]) >= 3:
        adj -= 4.0
        concerns.append("Three players who all need the puck")
    return adj * FIT_GAIN, reasons, concerns


def unit_fit(players: List[Any], unit: str = "forward") -> tuple:
    ps = [p for p in (players or []) if p is not None]
    if len(ps) < 2:
        return 62, [], []
    scores: List[float] = []
    reasons: List[str] = []
    concerns: List[str] = []
    for i in range(len(ps)):
        for j in range(i + 1, len(ps)):
            sc, r, c = pair_fit(ps[i], ps[j], unit)
            scores.append(sc)
            reasons.extend(x for x in r if x not in reasons)
            concerns.extend(x for x in c if x not in concerns)
    s = sum(scores) / len(scores)
    if unit == "forward" and len(ps) >= 3:
        adj, r, c = unit_coverage(ps)
        s += adj
        reasons.extend(r)
        concerns.extend(c)
    return int(round(_clampf(s, 10.0, 98.0))), reasons, concerns


def line_fit_read(players: List[Any], unit: str = "forward") -> Dict[str, Any]:
    ps = [p for p in (players or []) if p is not None]
    if len(ps) < 2:
        return {}
    score, reasons, concerns = unit_fit(ps, unit)
    verdict = _verdict(score)
    summary = "; ".join(reasons[:3]) if verdict in ("Excellent", "Good") and reasons else "; ".join((concerns or reasons)[:3])
    return {
        "score": int(score),
        "verdict": verdict,
        "summary": f"Fit: {verdict}" + (f" — {summary}" if summary else ""),
        "reasons": reasons,
        "concerns": concerns,
        "players": [{"name": profile(p)["name"], "tags": profile(p)["tags"]} for p in ps],
    }
