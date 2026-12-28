"""Draft ranking modifiers, scouting intel, league/team cleaning, transcendent talent.

CANONICAL PATH for live franchise draft board:
- Generation: SimEngine/app/sim_engine/league_hierarchy_bootstrap.py
- Ranking/ETA/sanity: this module (draft_ranking_logic.py)
- Board assembly: backend/services/franchise_sim.py :: build_draft_class_rankings()
- Profiles: backend/services/draft_prospect_profile.py (imports ETA from here)

Do not duplicate ranking/ETA logic in SimEngine franchise monolith mirrors.
"""
from __future__ import annotations

import hashlib
import logging
import re
from typing import Any, Dict, List, Mapping, Optional, Tuple
import logging as _logging_swallow
_swallowed_log = _logging_swallow.getLogger(__name__)

logger = logging.getLogger(__name__)

# Half-width of the displayed current-OVR band when a prospect is completely
# unscouted. The gauge should read like a tight scouting disagreement (~5 points
# wide), not a 30-point "we have no idea" range.
OVR_BAND_MAX_HALF_SPAN = 14.0


def _stable_unit(*parts: Any) -> float:
    """Deterministic float in [0,1) from arbitrary parts.

    Uses MD5 (stable across process launches) instead of Python's built-in
    hash(), whose salt changes every interpreter start and would make the same
    franchise produce different consensus / storyline results after a restart.
    """
    raw = "|".join(str(p) for p in parts)
    return int(hashlib.md5(raw.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def _stable_int(modulo: int, *parts: Any) -> int:
    raw = "|".join(str(p) for p in parts)
    return int(hashlib.md5(raw.encode()).hexdigest(), 16) % max(1, int(modulo))

TRANSCENDENT_CLASS_PROB = 0.0001
TRANSCENDENT_FORCE_DEBUG = False

GOALIE_CLASS_TIERS: List[Tuple[str, float, float]] = [
    ("weak", 0.25, -1.5),
    ("normal", 0.55, 0.0),
    ("strong", 0.15, 1.2),
    ("elite", 0.045, 2.5),
    ("generational", 0.005, 4.5),
]

_LEAGUE_PARENT_MAP = {
    "CHL_OHL": ("CHL", "OHL"),
    "CHL_WHL": ("CHL", "WHL"),
    "CHL_QMJHL": ("CHL", "QMJHL"),
    "OHL": ("CHL", "OHL"),
    "WHL": ("CHL", "WHL"),
    "QMJHL": ("CHL", "QMJHL"),
    "NCAA": ("NCAA", None),
    "USHL": ("USHL", None),
    "EU_J_SHL": (None, "J20 Nationell"),
    "EU_J_LIIGA": (None, "U20 SM-sarja"),
    "EU_J_DEL": (None, "DNL U20"),
    "EU_J_SWISS": (None, "U20 Elit"),
    "EU_J_CZ": (None, "Czech U20"),
    "EU_J_SK": (None, "Slovak U20"),
    "EU_J_KHL_JR": (None, "MHL"),
    "EU_J_NOR": (None, "Norway"),
    "EU_J_DEN": (None, "Denmark"),
    "EU_J_AUT": (None, "Austria"),
}

_LEAGUE_CODE_FRAGMENTS = re.compile(
    r"\b(CHL|EU_J|NCAA|USHL|AHL|WHL|OHL|QMJHL|SHL|LIIGA|DEL|SK|CZ)\b",
    re.I,
)

TRANSCENDENT_BACKSTORIES: List[Dict[str, Any]] = [
    {
        "key": "backyard_rink_kid",
        "title": "Backyard Rink Kid",
        "summary": "Creativity forged on backyard ice.",
        "traits": ["creativity", "drive", "pressure"],
        "full_text": "Family flooded the backyard every winter. Endless 1-on-1 games built hands, deception, and cold-weather toughness.",
    },
    {
        "key": "small_town_superstar",
        "title": "Small-Town Superstar",
        "summary": "The kid everyone knew by twelve.",
        "traits": ["pressure", "leadership", "drive"],
        "full_text": "Entire town packed the rink before he was a teenager. Carries expectation like a sweater.",
    },
    {
        "key": "late_bloomer",
        "title": "Late Bloomer",
        "summary": "Cut early, grew late, never forgot.",
        "traits": ["drive", "motor", "resilience"],
        "full_text": "Released from elite programs for size, then hit a growth spurt with a chip on his shoulder.",
    },
    {
        "key": "hockey_family_legacy",
        "title": "Hockey Family Legacy",
        "summary": "Raised around elite locker rooms.",
        "traits": ["hockey_iq", "poise", "pressure"],
        "full_text": "Grew up around pro habits, video sessions, and the unspoken standard of a hockey surname.",
    },
    {
        "key": "outdoor_pond_grinder",
        "title": "Outdoor Pond Grinder",
        "summary": "Rough ice built tough habits.",
        "traits": ["motor", "compete", "resilience"],
        "full_text": "Learned on choppy outdoor ice with bad skates and colder mornings than most kids ever see.",
    },
    {
        "key": "multi_sport_athlete",
        "title": "Multi-Sport Athlete",
        "summary": "Elite instincts from all-sport youth.",
        "traits": ["skating", "creativity", "athleticism"],
        "full_text": "Starred in multiple sports before committing fully to hockey, bringing unusual coordination and vision.",
    },
    {
        "key": "immigrant_family_dream",
        "title": "Immigrant Family Dream",
        "summary": "Family sacrifice fuels every shift.",
        "traits": ["drive", "gratitude", "pressure"],
        "full_text": "Family moved for opportunity. Hockey was expensive, so every shift carries gratitude and urgency.",
    },
    {
        "key": "undersized_skill_wizard",
        "title": "Undersized Skill Wizard",
        "summary": "Survived on IQ, hands, speed.",
        "traits": ["hands", "iq", "creativity"],
        "full_text": "Always the smallest player on the sheet, survived with deception, pace, and impossible hands.",
    },
    {
        "key": "captain_since_childhood",
        "title": "Captain Since Childhood",
        "summary": "Natural leader since street hockey.",
        "traits": ["leadership", "poise", "drive"],
        "full_text": "Organized neighborhood games, calmed teammates after losses, and demanded accountability early.",
    },
    {
        "key": "troublemaker_turned_competitor",
        "title": "Troublemaker Turned Competitor",
        "summary": "Fire redirected into winning.",
        "traits": ["compete", "edge", "motor"],
        "full_text": "Early discipline issues and hot temper were channeled into an obsessive hatred of losing.",
    },
]

ORIGIN_STORY_BY_KEY: Dict[str, Dict[str, Any]] = {str(s["key"]): dict(s) for s in TRANSCENDENT_BACKSTORIES}


def intel_label(confidence: float) -> str:
    c = float(confidence)
    if c <= 35:
        return "Unknown"
    if c <= 55:
        return "Limited"
    if c <= 75:
        return "Solid"
    if c <= 90:
        return "Strong"
    return "Locked"


def normalize_league_code(code: str, league_display: str = "") -> Dict[str, Optional[str]]:
    c = str(code or "").strip().upper()
    label = str(league_display or "").strip()
    try:
        from app.sim_engine.generation.prospect_league_teams import league_display_name

        clean = league_display_name(c)
    except Exception:
        clean = ""
    if not clean:
        parent, sub = _LEAGUE_PARENT_MAP.get(c, (None, None))
        if parent and sub:
            clean = sub
        elif parent:
            clean = parent
        elif sub:
            clean = sub
        elif label:
            if "Pro Jr" in label or re.search(r"\bjr\b", label, re.I):
                clean = label.split("/")[-1].strip()
            else:
                clean = label.split("/")[0].strip()[:24]
        else:
            clean = "Junior"
    clean = re.sub(r"^Pro\s*Jr\s*/\s*", "", clean, flags=re.I).strip()
    if " / " in clean and not clean.startswith("CHL"):
        clean = clean.split(" / ")[-1].strip()
    parent, sub = _LEAGUE_PARENT_MAP.get(c, (None, None))
    if sub and clean.lower() == sub.lower():
        parent = None
    return {"league_parent": parent, "league_sub": sub, "league_display": clean}


def fix_prospect_league_team_row(row: Dict[str, Any]) -> Dict[str, Any]:
    try:
        from app.sim_engine.generation.prospect_league_teams import apply_prospect_league_team_fix

        return apply_prospect_league_team_fix(row)
    except Exception:
        return row


def clean_team_name(team_name: str, league_code: str = "", league_display: str = "") -> str:
    try:
        from app.sim_engine.generation.prospect_league_teams import normalize_team_display

        resolved = normalize_team_display(team_name, league_code)
        if resolved:
            return resolved
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    raw = re.sub(r"\s+", " ", str(team_name or "").strip())
    if not raw:
        return ""
    raw = re.sub(r"\s+\d+$", "", raw)
    raw = re.sub(r"\s+EU\s*J(?:\s+[A-Z]{1,6})?\s*", " ", raw, flags=re.I)
    for marker in (" CHL ", " NCAA ", " USHL ", " AHL ", " EU_J "):
        idx = raw.find(marker)
        if idx > 0:
            raw = raw[:idx].strip()
    parts = raw.split()
    league_bits = set()
    lp = normalize_league_code(league_code, league_display)
    for bit in (lp.get("league_parent"), lp.get("league_sub"), league_code):
        if bit:
            league_bits.add(str(bit).upper().replace("_", " "))
    cleaned: List[str] = []
    for p in parts:
        pu = p.upper()
        if p.isdigit():
            continue
        if pu in ("EU", "J", "CHL", "NCAA", "USHL", "AHL", "WHL", "OHL", "QMJHL", "SK", "CZ", "SHL"):
            break
        if pu in league_bits or _LEAGUE_CODE_FRAGMENTS.fullmatch(pu):
            break
        if pu.replace("_", " ") in league_bits:
            break
        cleaned.append(p)
    if cleaned:
        return " ".join(cleaned[:3])
    for p in parts:
        if not p.isdigit() and p.upper() not in ("EU", "J", "SK"):
            return p
    return raw.split()[0] if parts else raw


def roll_goalie_class_strength(rng: Any) -> Tuple[str, float]:
    roll = float(getattr(rng, "random", lambda: 0.5)())
    acc = 0.0
    for label, weight, boost in GOALIE_CLASS_TIERS:
        acc += weight
        if roll <= acc:
            return label, boost
    return "normal", 0.0


def size_score_modifier(row: Dict[str, Any]) -> float:
    """Draft score adjustment for height/production translation."""
    pos = str(row.get("position") or "").upper()
    h = int(row.get("height_cm") or 0)
    prod = float(row.get("production_adjusted_score") or 0)
    ppg = float(row.get("ppg") or row.get("points_per_game") or 0)
    role = infer_prospect_role(row)
    pot = float(row.get("potential_score") or row.get("true_potential_score") or 0)

    if pos == "G":
        if 0 < h < 185:
            return -4.0 if float(row.get("potential_score") or 0) < 86 else -1.5
        return 0.0

    if pos in ("D", "LD", "RD", "LHD", "RHD"):
        if h > 0 and h < 183:
            if prod >= 1.0 or ppg >= 0.75:
                return -0.5
            if role in ("defensive_defenseman", "two_way_defenseman") and pot >= 76:
                return -0.5
            return -3.5
        return 0.0

    if h > 0 and h < 176:
        if prod >= 1.35 or ppg >= 1.25:
            return 0.5
        if prod >= 1.0 or ppg >= 0.95:
            return -1.5
        if role in ("two_way_center", "shutdown_center", "two_way_forward") and pot >= 78:
            return -1.0
        return -5.0
    return 0.0


# Role-aware junior production expectations (CHL-normalized PPG baselines).
_ROLE_EXPECTED_PPG: Dict[str, float] = {
    "sniper": 0.98,
    "playmaker": 0.94,
    "scoring_forward": 0.78,
    "power_forward": 0.72,
    "two_way_forward": 0.58,
    "two_way_center": 0.62,
    "shutdown_center": 0.48,
    "grinder": 0.38,
    "offensive_defenseman": 0.68,
    "two_way_defenseman": 0.42,
    "defensive_defenseman": 0.28,
    "goalie": 0.0,
}

_ROLE_PRODUCTION_WEIGHT: Dict[str, float] = {
    "goalie": 0.0,
    "sniper": 1.0,
    "playmaker": 1.0,
    "scoring_forward": 0.92,
    "power_forward": 0.85,
    "two_way_forward": 0.62,
    "two_way_center": 0.66,
    "shutdown_center": 0.48,
    "grinder": 0.38,
    "offensive_defenseman": 0.90,
    "two_way_defenseman": 0.52,
    "defensive_defenseman": 0.30,
}

_LEAGUE_PPG_SCALE: Dict[str, float] = {
    "CHL": 1.0,
    "OHL": 1.02,
    "WHL": 0.96,
    "QMJHL": 1.06,
    "USHL": 0.95,
    "NCAA": 0.72,
    "SHL": 0.40,
    "LIIGA": 0.45,
    "KHL": 0.36,
    "NL": 0.42,
    "DEL": 0.44,
    "CZE": 0.43,
    "SVK": 0.48,
    "EUROPE_PRO": 0.52,
    "EUROPE_JUNIOR": 0.86,
    "JUNIOR": 1.0,
    "AHL": 0.52,
}


# Rating-key → bucket classification is identical for players that share a ratings
# schema. Cache by frozenset(keys) so draft-board scans don't re-tokenize strings
# six times per prospect (~3s → tens of ms on a full junior pool).
_RATING_KEY_BUCKET_CACHE: Dict[frozenset, Dict[str, List[str]]] = {}


def _rating_key_buckets(ratings: Mapping[str, Any]) -> Dict[str, List[str]]:
    keyset = frozenset(ratings.keys())
    cached = _RATING_KEY_BUCKET_CACHE.get(keyset)
    if cached is not None:
        return cached
    buckets: Dict[str, List[str]] = {
        "def": [],
        "skate": [],
        "iq": [],
        "phys": [],
        "shoot": [],
        "pass": [],
    }
    for k in keyset:
        kl = str(k).lower()
        if any(x in kl for x in ("def", "stick", "gap", "block", "poke")):
            buckets["def"].append(k)
        if "skat" in kl or kl.startswith("skg_"):
            buckets["skate"].append(k)
        if any(x in kl for x in ("iq", "sense", "awareness")):
            buckets["iq"].append(k)
        if kl.startswith("phy_") or any(x in kl for x in ("strength", "physical", "reach", "body")):
            buckets["phys"].append(k)
        if any(x in kl for x in ("shoot", "shot", "finish", "release", "wrist", "one_timer", "snap")):
            buckets["shoot"].append(k)
        if any(x in kl for x in ("pass", "playmak", "vision", "distribut", "puck_skill", "hands")):
            buckets["pass"].append(k)
    # Bound cache growth for long-running servers with many ad-hoc schemas.
    if len(_RATING_KEY_BUCKET_CACHE) > 64:
        _RATING_KEY_BUCKET_CACHE.clear()
    _RATING_KEY_BUCKET_CACHE[keyset] = buckets
    return buckets


def _derive_dossier_identity(row: Dict[str, Any], player: Any) -> None:
    """Ensure archetype and play style exist on the row from ratings + junior production."""
    if getattr(player, "_identity_committed", False):
        arch = getattr(player, "archetype", None)
        ps = getattr(player, "playstyle", None)
        if arch is not None:
            row["dossier_archetype"] = str(getattr(arch, "value", arch) or "")
            row.setdefault("archetype", row["dossier_archetype"])
        if ps:
            row["playstyle"] = str(ps)
            row["dossier_play_style"] = str(ps).replace("_", " ").title()
        if row.get("dossier_archetype"):
            return

    if row.get("dossier_archetype"):
        row.setdefault("archetype", row.get("dossier_archetype"))
    else:
        pos = str(row.get("position") or getattr(player, "position", "") or "").upper()
        dev_arch = str(getattr(player, "_dev_archetype", "") or "").strip()
        if dev_arch and not getattr(player, "_identity_committed", False):
            row.setdefault("dossier_archetype", dev_arch)
            row.setdefault("archetype", dev_arch)
        elif pos == "G":
            reflex = float(row.get("reflexes") or row.get("reflex_score") or 0)
            puck = float(row.get("puck_handling") or row.get("puck_handling_score") or 0)
            if puck >= 72:
                arch = "PUCK_MOVING_G"
            elif reflex >= 80:
                arch = "ATHLETIC_G"
            else:
                arch = "BUTTERFLY_G"
            row["dossier_archetype"] = arch
            row.setdefault("archetype", arch)
        elif pos in ("D", "LD", "RD"):
            defense = float(row.get("def_rating") or row.get("defense") or 0)
            shot = float(row.get("shooting") or row.get("shooting_rating") or 0)
            skate = float(row.get("skating_rating") or row.get("skating") or 0)
            if defense >= 78 and defense >= shot + 2:
                arch = "SHUTDOWN_D"
            elif shot >= 76 and shot >= defense:
                arch = "OFFENSIVE_D"
            elif skate >= 78:
                arch = "TWO_WAY_D"
            else:
                arch = "MOBILE_D"
            row["dossier_archetype"] = arch
            row.setdefault("archetype", arch)
        else:
            shot = float(row.get("shooting") or row.get("shooting_rating") or 0)
            vision = float(row.get("passing") or row.get("iq_rating") or row.get("hockey_iq") or 0)
            skate = float(row.get("skating_rating") or row.get("skating") or 0)
            phys = float(row.get("physical_rating") or row.get("physical") or 0)
            defense = float(row.get("def_rating") or row.get("defense") or 0)
            if shot >= 82:
                arch = "SNIPER"
            elif vision >= 82:
                arch = "PLAYMAKER"
            elif phys >= 78 and phys >= shot:
                arch = "POWER_FORWARD"
            elif skate >= 76 and defense >= 72:
                arch = "TWO_WAY_F"
            else:
                arch = "TWO_WAY_F"
            row["dossier_archetype"] = arch
            row.setdefault("archetype", arch)

    if row.get("dossier_play_style") or row.get("playstyle"):
        if not row.get("dossier_play_style"):
            ps = str(row.get("playstyle") or "")
            row["dossier_play_style"] = ps.replace("_", " ").title() if ps else None
        return

    arch_key = str(row.get("dossier_archetype") or row.get("archetype") or "").upper()
    gp = int(row.get("gp") or row.get("games_played") or 0)
    goals = int(row.get("goals") or 0)
    assists = int(row.get("assists") or 0)
    points = int(row.get("points") or 0) or (goals + assists)
    ppg = float(row.get("ppg") or 0)
    if ppg <= 0 and gp > 0 and points > 0:
        ppg = points / gp
    pos = str(row.get("position") or "").upper()

    style = None
    arch_styles = {
        "SNIPER": "North-south finisher",
        "PLAYMAKER": "East-west distributor",
        "POWER_FORWARD": "Power north-south",
        "TWO_WAY_F": "Two-way detail",
        "TWO_WAY_D": "Two-way defense",
        "OFFENSIVE_D": "Puck-moving defense",
        "SHUTDOWN_D": "Shutdown defense",
        "MOBILE_D": "Transition defense",
        "PUCK_MOVING_G": "Puck-moving",
        "ATHLETIC_G": "Athletic",
        "BUTTERFLY_G": "Butterfly",
    }
    for prefix, label in arch_styles.items():
        if arch_key.startswith(prefix) or prefix in arch_key:
            style = label
            break
    if gp >= 10 and pos != "G":
        if goals >= assists * 1.15 and goals >= 12:
            style = "Volume shooter"
        elif assists >= goals * 1.2 and assists >= 14:
            style = "Playmaking pace"
        elif ppg >= 0.95:
            style = "Primary scorer"
        elif ppg <= 0.35 and pos in ("D", "LD", "RD"):
            style = "Stay-at-home defense"
    if not style:
        style = "Balanced"
    row["dossier_play_style"] = style
    row.setdefault("playstyle", style.lower().replace(" ", "_"))


def enrich_prospect_row_from_player(player: Any, row: Dict[str, Any]) -> None:
    """Attach playstyle, archetype, and rating summaries for role-aware ranking."""
    chem = getattr(player, "chemistry_profile", None)
    if isinstance(chem, dict):
        row.setdefault("playstyle", chem.get("playstyle"))
        if chem.get("defensive_buy_in") is not None:
            row.setdefault("defensive_buy_in", float(chem.get("defensive_buy_in")))
    arch = getattr(player, "archetype", None)
    if arch is not None and not row.get("archetype"):
        row.setdefault("archetype", str(getattr(arch, "value", arch) or ""))
    ps = getattr(player, "playstyle", None)
    if ps and not row.get("playstyle"):
        row["playstyle"] = str(ps)
    tier = str(getattr(player, "pipeline_tier", "") or "").strip()
    if tier:
        row.setdefault("pipeline_tier", tier)

    # Hidden truth: how far this prospect's true potential moved this season. Gated for the
    # public payload (scouting confidence / ceiling visibility) where the board row is built.
    try:
        from services.prospect_in_season_growth import prospect_growth_fields

        _chg = prospect_growth_fields(player).get("potential_change_season")
        if _chg is not None:
            row["_potential_change_true"] = int(_chg)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    ratings = getattr(player, "ratings", None)
    if not isinstance(ratings, dict):
        ratings = {}
    if not ratings:
        _attach_chapter_profile_to_row(player, row, {})
        _derive_dossier_identity(row, player)
        try:
            _apply_character_integrity(row, player)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        return

    def _avg_keys(keys: List[str]) -> float:
        vals = [float(ratings[k]) for k in keys if ratings.get(k) is not None]
        return sum(vals) / len(vals) if vals else 0.0

    # Ratings model v2: the snapshot numbers are the same section averages the dossier
    # shows under each chapter (no substring buckets, no stretch, no wobble).
    try:
        from app.sim_engine.entities.ratings_model import compute_chapter_breakdown  # noqa: WPS433

        _pos_hint = str(row.get("position") or getattr(player, "position", "F") or "F")
        _comp = compute_chapter_breakdown(ratings, getattr(getattr(player, "identity", None), "position", None) or _pos_hint)
    except Exception:
        _comp = {"chapters": {}, "breakdown": []}
    _sec: Dict[str, Optional[int]] = {}
    for _block in _comp.get("breakdown") or []:
        for _s in _block.get("sections") or []:
            _sec[f"{_block.get('chapter')}:{_s.get('title')}"] = _s.get("value")
    _ch = _comp.get("chapters") or {}
    _skate = _ch.get("transition")
    _shoot = _sec.get("offence:Shooting")
    _pass = _sec.get("offence:Playmaking")
    _def = _ch.get("defence")
    _phys = _ch.get("physical")
    _iq = _ch.get("mental")
    for _key, _val in (("def_rating", _def), ("skating_rating", _skate), ("iq_rating", _iq), ("physical_rating", _phys)):
        if _val:
            row.setdefault(_key, float(_val))
    pot = ratings.get("dev_potential")
    if pot is not None:
        row.setdefault("dev_potential", float(pot))
    for _key, _val in (("skating", _skate), ("shooting", _shoot), ("passing", _pass),
                       ("defense", _def), ("physical", _phys), ("hockey_iq", _iq)):
        if _val:
            row[_key] = int(_val)

    def _trait_100(val: Any) -> Optional[int]:
        if val is None:
            return None
        try:
            v = float(val)
        except (TypeError, ValueError):
            return None
        if v <= 0:
            return None
        return int(round(v * 100 if v <= 1.0 else v))

    psych = getattr(player, "psychology", None)
    traits = getattr(player, "traits", None)
    trait_src = psych or traits
    if trait_src is not None:
        for key in (
            "coachability",
            "competitiveness",
            "work_ethic",
            "leadership",
            "confidence",
            "maturity",
            "pressure_response",
            "mental_toughness",
            "sociability",
        ):
            raw = getattr(trait_src, key, None)
            scaled = _trait_100(raw)
            if scaled is not None:
                row.setdefault(key, scaled)
        coach = _trait_100(getattr(trait_src, "coachability", None))
        work = _trait_100(getattr(trait_src, "work_ethic", None))
        mature = _trait_100(getattr(trait_src, "maturity", None) or getattr(trait_src, "mental_toughness", None))
        if coach is not None or work is not None or mature is not None:
            composite = round(
                0.35 * (coach or 62)
                + 0.35 * (work or 62)
                + 0.30 * (mature or 58),
            )
            # Do not mirror player.personality `character` (~55 default) into chapter scoring.
            personality_char = getattr(player, "character", None)
            if personality_char is None or int(round(float(composite))) != int(round(float(personality_char))):
                if not bool(getattr(player, "character_concerns", False)):
                    row.setdefault("character_score", composite)

    _attach_chapter_profile_to_row(player, row, ratings if isinstance(ratings, dict) else {})

    arch_raw = getattr(player, "archetype", None)
    if arch_raw is not None:
        arch_str = str(getattr(arch_raw, "value", arch_raw) or "").strip()
        if arch_str:
            row.setdefault("dossier_archetype", arch_str)
            row.setdefault("archetype", arch_str)
    chem = getattr(player, "chemistry_profile", None)
    if isinstance(chem, dict):
        ps = chem.get("playstyle")
        if ps:
            row.setdefault("playstyle", str(ps))
            row.setdefault("chemistry_playstyle", str(ps))
            row.setdefault("dossier_play_style", str(ps).replace("_", " ").title())
    if getattr(player, "prospect_injured", False) or getattr(player, "_prospect_injury_games_remaining", 0):
        row["prospect_injured"] = True
        row["injured"] = True
        row["injury_status"] = getattr(player, "injury_status", None) or "Injured"
        row["injury_note"] = getattr(player, "injury_note", None) or row.get("injury_status")
    _derive_dossier_identity(row, player)
    try:
        _apply_character_integrity(row, player)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)


_SKATER_CHAPTER_IDS: Tuple[str, ...] = (
    "overall",
    "offence",
    "defence",
    "character",
    "mental",
    "transition",
    "physical",
    "potential",
)
_GOALIE_CHAPTER_IDS: Tuple[str, ...] = (
    "overall",
    "glove",
    "blocker",
    "stick",
    "potential",
)


def _rating_to_100(raw: Any) -> Optional[float]:
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return None
    if v <= 0:
        return None
    if v <= 1.0:
        v *= 100.0
    return v


def _player_type_for_position(pos: str) -> str:
    return "goalie" if str(pos or "").upper() == "G" else "skater"


def _player_psych_trait_100(player: Any, key: str) -> Optional[float]:
    """Read a psychology trait as 0–100; never use player.personality `character`."""
    for src in (getattr(player, "psychology", None), getattr(player, "traits", None)):
        if src is None:
            continue
        raw = src.get(key) if isinstance(src, dict) else getattr(src, key, None)
        scaled = _rating_to_100(raw)
        if scaled is not None:
            return scaled
    return None


def _resolve_character_chapter_score(
    row: Mapping[str, Any],
    player: Any = None,
    *,
    mental: int,
    ovr: int,
) -> int:
    """Character chapter score — attribute profile + psych traits, never personality `character`."""
    if bool(row.get("character_concerns")) or (
        player is not None and bool(getattr(player, "character_concerns", False))
    ):
        return _character_concern_score(row, player)

    # Ratings model v2: Character is the weighted average of the character sub-ratings
    # the dossier lists (leadership, professionalism, work ethic, coachability...).
    if player is not None:
        try:
            from app.sim_engine.entities.ratings_model import compute_player_chapters  # noqa: WPS433

            ch = (compute_player_chapters(player).get("chapters") or {}).get("character")
            if ch:
                return int(ch)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)

    if player is not None:
        profile = getattr(player, "attribute_profile", None)
        if isinstance(profile, dict):
            hidden = profile.get("hidden") or {}
            pos = str(row.get("position") or getattr(player, "position", "F") or "F")
            ptype = str(profile.get("player_type") or _player_type_for_position(pos))
            try:
                from app.sim_engine.entities.chapter_attributes import aggregate_chapter_score  # noqa: WPS433

                agg = aggregate_chapter_score("character", hidden, player_type=ptype)
                if agg is not None and float(agg) > 0:
                    return int(round(float(agg)))
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)

    trait_keys = (
        "coachability",
        "work_ethic",
        "maturity",
        "mental_toughness",
        "competitiveness",
        "sociability",
    )
    trait_vals: List[float] = []
    if player is not None:
        for key in trait_keys:
            v = _player_psych_trait_100(player, key)
            if v is not None:
                trait_vals.append(v)
    for key in trait_keys:
        raw = row.get(key)
        if raw is None:
            continue
        try:
            v = float(raw)
        except (TypeError, ValueError):
            continue
        if v <= 0:
            continue
        trait_vals.append(v * 100.0 if v <= 1.0 else v)

    anchor = float(max(mental or 0, ovr or 0) or 62)
    if trait_vals:
        trait_avg = sum(trait_vals) / len(trait_vals)
        # Blend trait reads with mental/ovr so uniform ~55 psych defaults don't flatten the class.
        return int(round(max(48.0, min(92.0, 0.45 * trait_avg + 0.35 * anchor + 0.20 * float(ovr or mental or 62)))))
    return int(round(max(48.0, min(92.0, anchor))))


# Character chapter below this marks a "Disastrous attitude" prospect (~bottom 5%).
CHARACTER_FLAG_CUTOFF = 47.0


def _character_concerns_flag(row: Mapping[str, Any], player: Any = None) -> bool:
    if _row_is_transcendent(row):
        return False
    if player is not None and (
        getattr(player, "is_transcendent", False)
        or getattr(player, "transcendent_talent", False)
        or str(getattr(player, "pipeline_tier", "") or "").lower() == "transcendent"
    ):
        return False
    if bool(row.get("character_concerns")):
        return True
    if player is not None:
        if bool(getattr(player, "character_concerns", False)):
            return True
        # A boom/bust projection is a development risk, not an attitude problem
        # (it already shows as Boom/Bust); it no longer flags character concerns.
        psych = getattr(player, "psychology", None)
        if psych is not None:
            try:
                coach = float(getattr(psych, "coachability", 0.55) or 0.55)
                anx = float(getattr(psych, "anxiety", 0.35) or 0.35)
                if coach <= 1.0:
                    coach *= 100.0
                if anx <= 1.0:
                    anx *= 100.0
                if coach < 38.0 or anx > 62.0:
                    return True
            except (TypeError, ValueError):
                pass
    try:
        # Judge the Character chapter (the number the dossier shows). `character_score`
        # can be the raw psych composite, which spreads almost uniformly, and reading it
        # first flagged ~25% of every class. The chapter's bottom tail (below
        # CHARACTER_FLAG_CUTOFF) plus the small generation roll lands near 8-10%.
        chapter = (row.get("chapter_profile") or {}).get("chapters", {}).get("character")
        if isinstance(chapter, dict):
            lo, hi = chapter.get("low"), chapter.get("high")
            chapter = (float(lo) + float(hi)) / 2.0 if lo is not None and hi is not None else None
        score = float(chapter or row.get("character_score") or 0)
        if 0 < score < CHARACTER_FLAG_CUTOFF:
            return True
    except (TypeError, ValueError):
        pass
    return False


def _character_concern_score(row: Mapping[str, Any], player: Any = None) -> int:
    """Deterministic sub-50 character for flagged prospects."""
    seed = str(row.get("key") or row.get("id") or getattr(player, "id", "") or row.get("name") or "")
    unit = _stable_unit(seed, "character_concern")
    return int(round(28.0 + unit * 19.0))


def _apply_character_integrity(row: Dict[str, Any], player: Any = None) -> None:
    """Keep character_concerns, character_score, and chapter character in sync."""
    concerns = _character_concerns_flag(row, player)
    if concerns:
        score = _character_concern_score(row, player)
        score = int(max(22, min(49, score)))
        row["character_concerns"] = True
        row["character_score"] = score
        row["character"] = score
        row["character_attitude"] = "disastrous"
        row["attitude_label"] = "Disastrous attitude"
        row.setdefault(
            "scout_character_note",
            "Multiple teams flagged attitude, coachability, and off-ice reliability concerns.",
        )
        for key, val in (
            ("coachability", max(22.0, float(score) - 8.0)),
            ("maturity", max(20.0, float(score) - 12.0)),
            ("work_ethic", max(24.0, float(score) - 6.0)),
            ("sociability", max(18.0, float(score) - 14.0)),
            ("competitiveness", max(26.0, float(score) - 4.0)),
        ):
            try:
                cur = float(row.get(key) or 0)
            except (TypeError, ValueError):
                cur = 0.0
            if cur <= 0 or cur >= 50.0:
                row[key] = round(val, 1)
        payload = row.get("chapter_profile")
        if isinstance(payload, dict):
            chapters = dict(payload.get("chapters") or {})
            chapters["character"] = score
            row["chapter_profile"] = {**payload, "chapters": chapters}
        if player is not None:
            setattr(player, "character_concerns", True)
        return

    row["character_concerns"] = False
    chapter_char = None
    if isinstance(row.get("chapter_profile"), dict):
        try:
            chapter_char = int(round(float((row["chapter_profile"].get("chapters") or {}).get("character") or 0)))
        except (TypeError, ValueError):
            chapter_char = None
    score_raw = row.get("character_score")
    if (score_raw is None or score_raw == 0) and chapter_char and chapter_char > 0:
        score_raw = chapter_char
    elif chapter_char and chapter_char > 0:
        try:
            existing = int(round(float(score_raw or 0)))
        except (TypeError, ValueError):
            existing = 0
        # Chapter scoring blends psych + OVR; prefer it over stale personality mirrors (~55).
        if existing <= 0 or (existing < 58 and chapter_char > existing):
            score_raw = chapter_char
    if score_raw is None and isinstance(row.get("chapter_profile"), dict):
        score_raw = (row["chapter_profile"].get("chapters") or {}).get("character")
    try:
        score = int(round(float(score_raw or row.get("character") or 0)))
    except (TypeError, ValueError):
        score = 0
    if score > 0:
        row["character_score"] = score
        row["character"] = score


def _rating_avg_matching(ratings: Mapping[str, Any], *needles: str) -> Optional[int]:
    vals: List[float] = []
    for key, raw in ratings.items():
        kl = str(key).lower()
        if not any(n in kl for n in needles):
            continue
        v = _rating_to_100(raw)
        if v is not None:
            vals.append(v)
    if not vals:
        return None
    return int(round(sum(vals) / len(vals)))


_CHAPTER_SPREAD_STRETCH = 2.6
_CHAPTER_NOISE = 4


def _player_seed_key(player: Any, row: Mapping[str, Any]) -> str:
    for src in (row.get("key"), row.get("player_id"), row.get("id"), getattr(player, "id", None),
                getattr(player, "player_id", None)):
        if src not in (None, ""):
            return str(src)
    ident = getattr(player, "identity", None)
    return str(getattr(ident, "name", None) or row.get("name") or "prospect")


def _profile_biases(row: Mapping[str, Any], player: Any, keys: List[str]) -> Dict[str, float]:
    """Position / archetype shape so a sniper, a shutdown D and a grinder read differently."""
    pos = str(row.get("position") or getattr(player, "position", "") or "").upper()
    pos = str(getattr(pos, "value", pos))
    arch = getattr(player, "archetype", None)
    blob = " ".join(
        str(x or "")
        for x in (
            row.get("archetype"), row.get("playstyle"), row.get("dossier_archetype"),
            row.get("dossier_play_style"), getattr(arch, "value", arch), getattr(player, "playstyle", None),
        )
    ).lower().replace("_", " ")
    b: Dict[str, float] = {k: 0.0 for k in keys}

    def add(k: str, v: float) -> None:
        if k in b:
            b[k] += v

    if "G" == pos:
        if "athlet" in blob or "hybrid" in blob:
            add("glove", 3); add("stick", -1)
        if "position" in blob or "butterfly" in blob or "technical" in blob:
            add("blocker", 3); add("stick", 1)
        return b
    if pos in ("D", "LD", "RD"):
        add("defence", 3); add("offence", -2); add("physical", 1)
    elif pos == "C":
        add("offence", 1); add("mental", 2); add("defence", 1)
    else:
        add("offence", 3); add("defence", -3); add("transition", 1)
    for needles, shifts in (
        (("sniper", "shooter", "scor"), {"offence": 5, "defence": -3}),
        (("playmak", "puck mov", "quarterback", "offensive"), {"offence": 4, "mental": 2, "defence": -2}),
        (("power forward", "power-forward"), {"physical": 5, "offence": 2, "transition": -2}),
        (("enforcer", "grinder", "agitator", "physical", "crash"), {"physical": 6, "offence": -4}),
        (("two way", "two-way", "200"), {"defence": 3, "mental": 2}),
        (("shutdown", "stay at home", "defensive", "checking"), {"defence": 6, "offence": -5}),
        (("speed", "dangler", "transition", "rush", "skating"), {"transition": 6, "physical": -2}),
        (("cerebral", "smart", "iq", "heady"), {"mental": 5}),
    ):
        if any(n in blob for n in needles):
            for k, v in shifts.items():
                add(k, v)
    return b


def _spread_chapters(
    player: Any,
    row: Mapping[str, Any],
    ovr: int,
    raw: Dict[str, Optional[float]],
    *,
    salt: str = "ch",
) -> Dict[str, int]:
    """Turn compressed bucket averages into a readable profile around OVR.

    Each chapter averages 10-15 sim attributes, so every bucket regresses to the
    player's mean and the board shows the overall in every column. Stretch the
    deviations, add position / archetype shape and a stable per-player wobble.
    """
    keys = list(raw.keys())
    known = [float(v) for v in raw.values() if v is not None]
    mean = sum(known) / len(known) if known else float(ovr)
    biases = _profile_biases(row, player, keys)
    seed = _player_seed_key(player, row)
    out: Dict[str, float] = {}
    for k in keys:
        v = raw.get(k)
        dev = (float(v) - mean) * _CHAPTER_SPREAD_STRETCH if v is not None else 0.0
        noise = (_stable_int(2 * _CHAPTER_NOISE + 1, seed, salt, k) - _CHAPTER_NOISE)
        out[k] = ovr + dev + biases.get(k, 0.0) + noise
    # Keep the profile centred on the overall so it still "adds up".
    if out:
        shift = (sum(out.values()) / len(out)) - ovr
        for k in out:
            out[k] -= shift
    if out and max(out.values()) - min(out.values()) < 6:
        # Still flat (no ratings, no archetype): force a visible strongest / weakest tool.
        ordered = sorted(keys, key=lambda kk: _stable_int(1000, seed, salt, "rank", kk))
        out[ordered[0]] += 4
        out[ordered[-1]] -= 4
    return {k: int(max(25, min(99, round(v)))) for k, v in out.items()}


def _infer_chapter_payload(player: Any, row: Dict[str, Any], ratings: Mapping[str, Any]) -> Dict[str, Any]:
    pos = str(row.get("position") or getattr(player, "position", "F") or "F")
    ptype = _player_type_for_position(pos)
    try:
        ovr = int(round(float(
            row.get("true_ovr")
            or row.get("overall")
            or row.get("effective_ovr")
            or getattr(player, "overall", 0)
            or 0
        )))
    except (TypeError, ValueError):
        ovr = 0
    try:
        pot = int(round(float(
            row.get("potential_score")
            or row.get("dev_potential")
            or getattr(player, "potential", 0)
            or (ovr + 4 if ovr else 0)
        )))
    except (TypeError, ValueError):
        pot = ovr + 4 if ovr else 0

    # Ratings model v2: chapters are the weighted averages of the sub-ratings listed
    # under each one (ratings_model.SKATER_CHAPTERS / GOALIE_CHAPTERS). No stretch, no
    # archetype nudge and no random wobble: the numbers are the player's ratings.
    try:
        from app.sim_engine.entities.ratings_model import compute_chapter_breakdown  # noqa: WPS433

        comp = compute_chapter_breakdown(dict(ratings or {}), pos, overall=ovr or None, potential=pot or None)
    except Exception:
        comp = {"chapters": {}, "breakdown": [], "extras": []}
    chapters = dict(comp.get("chapters") or {})
    chapters.setdefault("overall", ovr)
    chapters.setdefault("potential", pot)
    if ptype != "goalie":
        chapters["character"] = _resolve_character_chapter_score(
            row, player, mental=int(chapters.get("mental") or ovr), ovr=ovr
        )
    return {
        "schema_version": 2,
        "player_type": ptype,
        "chapters": {k: int(v) for k, v in chapters.items() if v is not None},
        "overall_source": "ratings",
        "breakdown": comp.get("breakdown") or [],
        "extras": comp.get("extras") or [],
    }


def _merge_chapter_payloads(primary: Optional[Dict[str, Any]], fallback: Dict[str, Any]) -> Dict[str, Any]:
    inferred = dict(fallback or {})
    if not primary:
        return inferred
    merged = dict(primary)
    chapters = dict(merged.get("chapters") or {})
    for key, val in (inferred.get("chapters") or {}).items():
        chapters.setdefault(str(key), int(val))
    merged["chapters"] = chapters
    if not merged.get("player_type"):
        merged["player_type"] = inferred.get("player_type")
    return merged


def _attach_chapter_profile_to_row(player: Any, row: Dict[str, Any], ratings: Mapping[str, Any]) -> None:
    """Expose chapter-based ratings (overall/offence/defence/...) for draft UI."""
    inferred = _infer_chapter_payload(player, row, ratings)
    payload: Optional[Dict[str, Any]] = None
    try:
        from app.sim_engine.entities.chapter_attributes import serialize_chapter_profile_for_api  # noqa: WPS433

        payload = serialize_chapter_profile_for_api(player)
    except Exception:
        payload = None

    if isinstance(payload, dict):
        _skill_keys = [k for k in (payload.get("chapters") or {}) if k not in ("overall", "potential", "character")]
        _vals = []
        for _k in _skill_keys:
            try:
                _vals.append(int((payload.get("chapters") or {})[_k]))
            except (TypeError, ValueError):
                pass
        if len(_vals) >= 3 and max(_vals) - min(_vals) <= 2:
            # Collapsed profile (every chapter == overall): use the shaped inference instead.
            payload = {**payload, "chapters": {
                k: v for k, v in (payload.get("chapters") or {}).items() if k not in _skill_keys
            }}
    payload = _merge_chapter_payloads(payload, inferred)
    chapters = dict(payload.get("chapters") or {})
    ptype = str(payload.get("player_type") or inferred.get("player_type") or "skater")
    required = _GOALIE_CHAPTER_IDS if ptype == "goalie" else _SKATER_CHAPTER_IDS
    fallback_chapters = dict(inferred.get("chapters") or {})
    for key in required:
        if key not in chapters or chapters.get(key) in (None, 0):
            if key in fallback_chapters:
                chapters[key] = fallback_chapters[key]
    if ptype != "goalie" and "character" in required:
        mental = int(chapters.get("mental") or fallback_chapters.get("mental") or 0)
        ovr = int(chapters.get("overall") or fallback_chapters.get("overall") or 0)
        chapters["character"] = _resolve_character_chapter_score(row, player, mental=mental, ovr=ovr)
    payload["chapters"] = {k: int(v) for k, v in chapters.items() if v is not None}

    try:
        from services.auto_scout import attach_auto_scout

        attach_auto_scout(player, row)
    except Exception:
        pass
    row["chapter_profile"] = payload
    for key, val in payload["chapters"].items():
        try:
            row[str(key)] = int(val)
        except (TypeError, ValueError):
            pass
    _apply_character_integrity(row, player)


def infer_prospect_role(row: Mapping[str, Any]) -> str:
    pos = str(row.get("position") or "").upper()
    if pos == "G":
        return "goalie"
    blob = " ".join(
        str(row.get(k) or "")
        for k in ("playstyle", "archetype", "player_type", "dossier_archetype", "dossier_play_style")
    ).lower().replace("_", " ")
    if pos in ("D", "LD", "RD", "LHD", "RHD"):
        if "offensive" in blob or "puck mover" in blob or "puck-moving" in blob or "quarterback" in blob:
            return "offensive_defenseman"
        if "shutdown" in blob or "stay at home" in blob:
            return "defensive_defenseman"
        if "defensive" in blob and "offensive" not in blob:
            return "defensive_defenseman"
        if "two" in blob:
            return "two_way_defenseman"
        return "offensive_defenseman"
    if pos == "C":
        if "shutdown" in blob:
            return "shutdown_center"
        if "two" in blob or "200" in blob:
            return "two_way_center"
    if "enforcer" in blob or "tough" in blob or "fighter" in blob:
        return "enforcer"
    if "sniper" in blob or "shooter" in blob:
        return "sniper"
    if "playmaker" in blob or "passer" in blob:
        return "playmaker"
    if "power" in blob:
        return "power_forward"
    if "grinder" in blob or "checker" in blob or "energy" in blob:
        return "grinder"
    if "two" in blob:
        return "two_way_forward" if pos != "C" else "two_way_center"
    ppg = float(row.get("ppg") or row.get("points_per_game") or 0)
    ovr = float(row.get("true_ovr") or 0)
    if pos == "C" and ppg < 0.58 and ovr >= 70:
        return "shutdown_center" if ppg < 0.48 else "two_way_center"
    if pos in ("D", "LD", "RD", "LHD", "RHD") and ppg < 0.42 and ovr >= 70:
        return "defensive_defenseman"
    return "scoring_forward"


def _league_ppg_scale(row: Mapping[str, Any]) -> float:
    key = str(row.get("league_scoring_profile") or row.get("league_code") or "JUNIOR").upper()
    if key in _LEAGUE_PPG_SCALE:
        return _LEAGUE_PPG_SCALE[key]
    if key.startswith("CHL"):
        return 1.0
    if key.startswith("EU_J"):
        return _LEAGUE_PPG_SCALE["EUROPE_JUNIOR"]
    return _LEAGUE_PPG_SCALE.get("JUNIOR", 0.88)


def _role_expected_ppg(row: Mapping[str, Any], role: str) -> float:
    base = _ROLE_EXPECTED_PPG.get(role, 0.65)
    scale = _league_ppg_scale(row)
    ovr = float(row.get("true_ovr") or 0)
    pot = _true_pot(dict(row))
    talent = max(0.55, min(1.18, (ovr / 99.0) * 0.65 + (pot / 99.0) * 0.45))
    age = int(row.get("age") or 18)
    age_mult = 1.06 if age >= 20 else (1.02 if age == 19 else (0.94 if age <= 17 else 1.0))
    # Draft-year production runs hotter than it used to; expect more of it too.
    return base * scale * talent * age_mult * (1.10 if age in (17, 18) else 1.0)


def _league_difficulty(key: str) -> float:
    """League scoring difficulty from the scoring module's profiles (single source of truth)."""
    try:
        from app.sim_engine.generation.prospect_league_scoring import get_league_scoring_profile

        return float(get_league_scoring_profile(key or "JUNIOR").get("difficulty", 0.62))
    except Exception:
        if key in ("QMJHL", "OHL", "CHL", "WHL") or key.startswith("CHL"):
            return 0.62
        if key == "NCAA":
            return 0.82
        if key in ("SHL", "LIIGA", "EUROPE_JUNIOR", "DEL") or key.startswith("EU_"):
            return 0.88
        return 0.62


def _ppg_to_production_score(ppg: float, row: Mapping[str, Any]) -> float:
    # Read the SAME source fields as _league_ppg_scale so a row with league_code
    # but no league_scoring_profile is normalized consistently by both functions.
    key = str(row.get("league_scoring_profile") or row.get("league_code") or "").upper()
    # Read on the CHL's scale: a point is worth more where points are harder to get.
    try:
        from app.sim_engine.generation.prospect_league_scoring import (
            LEAGUE_PPG_SCALE,
            normalize_prospect_league_key,
        )

        adj = ppg / LEAGUE_PPG_SCALE.get(normalize_prospect_league_key(key or "JUNIOR"), 1.0) * 0.80
    except Exception:
        adj = ppg * 0.80
    if int(row.get("age") or 18) >= 20:
        adj *= 0.82
    return max(0.0, adj)


def compute_role_adjusted_production(row: Dict[str, Any]) -> float:
    """Normalize junior scoring by playstyle/position expectations."""
    role = infer_prospect_role(row)
    if role == "goalie":
        return 0.0

    raw = float(row.get("production_adjusted_score") or 0)
    ppg = float(row.get("ppg") or row.get("points_per_game") or 0)
    if raw <= 0 and ppg > 0:
        raw = _ppg_to_production_score(ppg, row)

    expected_ppg = _role_expected_ppg(row, role)
    expected_prod = _ppg_to_production_score(expected_ppg, row)
    if expected_prod <= 0.04:
        return round(raw, 3)

    ratio = raw / expected_prod
    weight = _ROLE_PRODUCTION_WEIGHT.get(role, 0.75)
    if ratio >= 1.40:
        adj = raw * (1.0 + min(0.45, (ratio - 1.0) * 0.30 * weight))
    elif ratio >= 1.0:
        adj = raw * (0.88 + (ratio - 1.0) * 0.22 * weight)
    elif ratio >= 0.72:
        adj = raw * (0.78 + (ratio - 0.72) * 0.55)
    else:
        shortfall = min(1.0, (0.72 - ratio) / 0.72)
        adj = raw * max(0.30, 1.0 - shortfall * weight * 0.62)

    return round(min(2.4, max(0.0, adj)), 3)


def compute_defensive_projection_bonus(row: Dict[str, Any]) -> float:
    """Reward shutdown D / two-way C profiles when tools and projection support it."""
    role = infer_prospect_role(row)
    if role not in ("defensive_defenseman", "two_way_defenseman", "shutdown_center", "two_way_center"):
        return 0.0

    pot = _true_pot(row)
    ovr = float(row.get("true_ovr") or 0)
    if pot < 72 or ovr < 66:
        return 0.0

    def_r = float(row.get("def_rating") or 0)
    skate = float(row.get("skating_rating") or 0)
    iq = float(row.get("iq_rating") or 0)
    phys = float(row.get("physical_rating") or 0)
    h = int(row.get("height_cm") or 0)
    buy_in = float(row.get("defensive_buy_in") or 55)

    tool_score = 0.0
    if def_r > 0:
        tool_score += max(0.0, def_r - 68.0) * 0.09
    if skate > 0:
        tool_score += max(0.0, skate - 70.0) * 0.07
    if iq > 0:
        tool_score += max(0.0, iq - 68.0) * 0.06
    if phys > 0:
        tool_score += max(0.0, phys - 70.0) * 0.05
    if h >= 193:
        tool_score += 0.9
    elif h >= 188:
        tool_score += 0.45
    tool_score += max(0.0, buy_in - 58.0) * 0.05
    tool_score += max(0.0, pot - 74.0) * 0.13
    tool_score += max(0.0, ovr - 70.0) * 0.11

    ppg = float(row.get("ppg") or row.get("points_per_game") or 0)
    if role == "defensive_defenseman":
        mult = 1.18 if ppg <= 0.55 else 0.88
    elif role == "shutdown_center":
        mult = 1.12 if ppg <= 0.75 else 0.90
    else:
        mult = 0.96

    bonus = tool_score * mult
    max_bonus = 7.5 if pot >= 82 else (5.5 if pot >= 76 else 3.5)
    return min(max_bonus, bonus)


def build_draft_rank_reason_codes(row: Dict[str, Any]) -> List[str]:
    """Scouting reason codes explaining why a prospect ranks where they do."""
    codes: List[str] = []
    role = infer_prospect_role(row)
    ppg = float(row.get("ppg") or row.get("points_per_game") or 0)
    prod = float(row.get("production_adjusted_score") or 0)
    role_adj = float(row.get("role_adjusted_production") or compute_role_adjusted_production(row))
    pot = _true_pot(row)
    ovr = float(row.get("true_ovr") or 0)
    def_bonus = float(row.get("defensive_projection_bonus") or compute_defensive_projection_bonus(row))

    if role != "goalie":
        if ppg >= 1.75 or prod >= 1.65:
            codes.append("elite_junior_production")
        elif ppg >= 1.25 or prod >= 1.25:
            codes.append("high_junior_production")
        if role_adj > prod * 1.08 and prod > 0:
            codes.append("role_adjusted_production")

    if role == "defensive_defenseman" and def_bonus >= 3.0:
        codes.append("defensive_defenseman_projection")
    elif role == "shutdown_center" and def_bonus >= 3.0:
        codes.append("shutdown_center_projection")
    elif role in ("two_way_center", "two_way_defenseman") and def_bonus >= 2.5:
        codes.append("two_way_center_value" if "center" in role else "defensive_role_context")

    if role in ("defensive_defenseman", "two_way_defenseman") and ppg < 0.48 and pot >= 76 and ovr >= 70:
        codes.append("low_scoring_toolsy_defenseman")

    expected = _role_expected_ppg(row, role)
    if role in ("sniper", "playmaker", "scoring_forward", "offensive_defenseman", "power_forward"):
        if ppg > 0 and ppg < expected * 0.62 and ovr >= 68:
            codes.append("offensive_role_underproduction")
        if ppg > 0 and ppg < expected * 0.48:
            codes.append("production_concern")

    if role in ("defensive_defenseman", "shutdown_center", "grinder") and ppg < 0.55:
        codes.append("defensive_role_context")

    wjc_gp = int(row.get("wjc_gp") or row.get("wjc_games") or 0)
    wjc_pts = int(row.get("wjc_points") or 0)
    if wjc_gp >= 3 and wjc_pts >= 4:
        codes.insert(0, "wjc_standout")
    elif wjc_gp > 0 and wjc_pts >= 2:
        codes.insert(0, "wjc_positive")
    if float(row.get("wjc_draft_boost") or 0) >= 3:
        codes.insert(0, "wjc_stock_riser")

    return codes[:6]


_PRODUCTION_LIFT_NEUTRAL = 8.0


def _production_ceiling_lift(row: Mapping[str, Any], prod: float, ppg: float) -> float:
    """Ceiling lift the market reads from production.

    Junior/minor PPG is generated from ratings, role and league, so raw points mostly restate
    ability that `ovr` already carries (and inflate whole leagues). The lift is therefore
    `neutral + (lift earned - lift expected for this ovr/role/league)`: a player matching his
    expectation gets the neutral lift in ANY league; only real over/under-production moves it.
    """
    earned = min(16.0, prod * 9.5 + ppg * 4.0)
    role = infer_prospect_role(row)
    if role == "goalie":
        return earned
    exp_ppg = _role_expected_ppg(row, role)
    exp_prod = _ppg_to_production_score(exp_ppg, row)
    expected = min(16.0, exp_prod * 9.5 + exp_ppg * 4.0)
    return max(0.0, min(16.0, _PRODUCTION_LIFT_NEUTRAL + (earned - expected)))


def _row_is_transcendent(row: Mapping[str, Any]) -> bool:
    if row.get("is_transcendent") or row.get("transcendent_talent") or row.get("cant_miss"):
        return True
    return str(row.get("pipeline_tier") or "").lower() == "transcendent"


def stamp_transcendent_public_entry(entry: Dict[str, Any]) -> None:
    """The transcendent is public knowledge: rank-ready 99, full file, no fog."""
    if not _row_is_transcendent(entry):
        return
    entry["is_transcendent"] = True
    entry["transcendent_talent"] = True
    entry["cant_miss"] = True
    entry["pipeline_tier"] = "transcendent"
    entry["true_ovr"] = 99.0
    entry["overall"] = 99
    entry["ovr_revealed"] = True
    entry["current_ovr_estimate"] = 99.0
    entry["current_ovr_range"] = [99.0, 99.0]
    entry["public_ovr_low"] = 99.0
    entry["public_ovr_high"] = 99.0
    entry["public_ovr_spread"] = 0.0
    entry["ovr_range"] = {"low": 99.0, "high": 99.0}
    entry["potential_score"] = 99.0
    entry["true_potential_score"] = 99.0
    entry["consensus_potential_score"] = 99.0
    entry["expected_ceiling_estimate"] = 99.0
    entry["potential_range"] = {"low": 99.0, "high": 99.0}
    entry["ceiling_range"] = {"low": 99.0, "high": 99.0}
    entry["floor_score"] = 99.0
    entry["ceiling_score"] = 99.0
    entry["outcome_band"] = "Can't Miss"
    entry["ceiling_hidden"] = False
    entry["ceiling_state"] = "revealed"
    entry["ceiling_visibility"] = 1.0
    entry["scouted_percentage"] = 100.0
    entry["user_scouted_percentage"] = 100.0
    entry["public_scouting_confidence"] = 100.0
    entry["scouting_confidence"] = 100.0
    entry["character_concerns"] = False
    entry["is_bust_risk"] = False
    entry["boom_bust"] = False
    entry["risk"] = "Low"
    entry["scout_confidence"] = "High"
    entry["scout_projection"] = "Can't Miss"
    tags = [
        str(t)
        for t in (entry.get("scout_tags") or [])
        if "conf" not in str(t).lower() and str(t).lower() != "character"
    ]
    if "Can't Miss" not in tags:
        tags.insert(0, "Can't Miss")
    entry["scout_tags"] = tags[:4]
    entry["intel_label"] = "Can't Miss"


def pin_transcendent_first(prospects: List[Dict[str, Any]]) -> None:
    """Public and internal order both open with the transcendent."""
    idx = next((i for i, row in enumerate(prospects) if _row_is_transcendent(row)), None)
    if idx is None or idx == 0:
        return
    prospects.insert(0, prospects.pop(idx))


def compute_consensus_potential_evaluation(row: Dict[str, Any]) -> float:
    """League/market-facing ceiling estimate from observable signals.

    A transcendent is already public: the market reads him at 99. Everyone else
    is earned from production, tools, size, age and league, with no hidden
    potential or generational-goalie shortcut.
    """
    if _row_is_transcendent(row):
        return 99.0
    ovr = float(row.get("true_ovr") or 0)
    prod = float(row.get("production_adjusted_score") or 0)
    ppg = float(row.get("ppg") or row.get("points_per_game") or 0)
    age = int(row.get("age") or 18)
    # A 19-year-old's 1.6 points per game is about an 18-year-old's 1.2.
    # The ceiling reads the age-relative number, not the raw junior total.
    if age == 19:
        prod, ppg = prod * 0.78, ppg * 0.75
    elif age == 20:
        prod, ppg = prod * 0.66, ppg * 0.62
    elif age >= 21:
        prod, ppg = prod * 0.55, ppg * 0.50
    h = int(row.get("height_cm") or 0)
    code = str(row.get("league_code") or "").upper()
    pos = str(row.get("position") or "").upper()

    prod_lift = _production_ceiling_lift(row, prod, ppg)
    production_ceiling = ovr + prod_lift

    tool_lift = 0.0
    def_r = float(row.get("def_rating") or 0)
    skate = float(row.get("skating_rating") or 0)
    iq = float(row.get("iq_rating") or 0)
    if def_r > 0:
        tool_lift += max(0.0, def_r - 68.0) * 0.22
    if skate > 0:
        tool_lift += max(0.0, skate - 70.0) * 0.18
    if iq > 0:
        tool_lift += max(0.0, iq - 68.0) * 0.16
    tools_ceiling = ovr + tool_lift

    if pos == "G":
        # No generational_goalie truth shortcut — goalie ceiling is read from
        # current ability + observable production/tools like everyone else.
        return round(max(50.0, min(92.0, ovr * 0.62 + production_ceiling * 0.38 + tool_lift)), 1)

    market = production_ceiling * 0.58 + tools_ceiling * 0.42

    if prod >= 1.20:
        market += 2.5
    elif ovr >= 86 and prod >= 1.05:
        market += 4.0
    elif ovr >= 82 and prod >= 1.25:
        market += 2.5
    elif prod < 0.32:
        market -= 3.5
    if code.startswith("EU_J") and code not in ("EU_J_SHL", "EU_J_LIIGA", "EU_J_DEL"):
        market -= 2.8
    elif code in ("CHL_OHL", "CHL_WHL", "CHL_QMJHL", "NCAA", "USHL"):
        market += 1.2
    if 0 < h < 178 and pos not in ("G", "D", "LD", "RD", "LHD", "RHD"):
        market -= 2.6
    elif h >= 193:
        market += 1.4
    if skate > 0 and skate < 62:
        market -= 3.2
    elif skate >= 80:
        market += 1.6
    # An overager is closer to his peak, so the projectable ceiling is lower.
    if age >= 21:
        market -= 6.0
    elif age >= 20:
        market -= 4.0
    elif age >= 19:
        market -= 2.5
    elif age <= 17:
        market += 1.2
    if row.get("character_concerns"):
        market -= 2.4
    if row.get("is_bust_risk"):
        market -= 1.6

    key = str(row.get("key") or row.get("name") or "")
    hsh = _stable_int(1000, key, row.get("draft_year") or "", row.get("franchise_seed") or "")
    market += ((hsh % 17) - 8) * 0.45

    # A big junior year raises the ceiling for a first-year eligible, not for
    # someone who already had a draft and came back older.
    if age <= 18 and prod >= 1.15:
        market = max(market, ovr + min(8.0, prod * 3.0))

    late = bool(
        row.get("is_gem")
        or row.get("late_bloomer")
        or str(row.get("public_miss_type") or "") == "late_bloomer"
    )
    if age >= 21:
        market = min(market, ovr + (8.0 if late else 4.0))
    elif age >= 20:
        market = min(market, ovr + (10.0 if late else 6.0))
    elif age >= 19:
        market = min(market, ovr + (12.0 if late else 8.0))

    return round(max(50.0, min(97.0, market)), 1)


def compute_enhanced_draft_score(row: Dict[str, Any]) -> float:
    ovr = float(row.get("true_ovr") or 0)
    pot = float(
        row.get("consensus_potential_score")
        or row.get("potential_score")
        or ovr
    )
    role = infer_prospect_role(row)

    if role == "goalie":
        prod_adj = 0.0
    else:
        role_adj = compute_role_adjusted_production(row)
        raw_prod = float(row.get("production_adjusted_score") or 0)
        weight = _ROLE_PRODUCTION_WEIGHT.get(role, 0.75)
        age = int(row.get("age") or 18)
        prod_adj = role_adj * 0.74 + raw_prod * 0.26 * weight
        if age == 19:
            prod_adj *= 0.92
        elif age == 20:
            prod_adj *= 0.84
        elif age >= 21:
            prod_adj *= 0.75
        row["prospect_role"] = role
        row["role_adjusted_production"] = role_adj

    def_bonus = compute_defensive_projection_bonus(row)
    row["defensive_projection_bonus"] = round(def_bonus, 2)

    # Projection still leads, but in-season production must be able to move the
    # board (breakout years / cold stretches) instead of sitting under pot/ovr.
    score = ovr * 0.28 + pot * 0.42 + prod_adj * 7.0 + def_bonus
    age = int(row.get("age") or 18)
    # Overagers are discounted, not walled off: about one pick in five is a
    # 19/20-year-old or an older European. A scouted late bloomer is discounted less.
    _late = bool(row.get("late_bloomer"))
    if age == 19:
        score *= 0.96 if _late else 0.93
    elif age == 20:
        score *= 0.92 if _late else 0.86
    elif age >= 21:
        score *= 0.86 if _late else 0.78
    if role == "goalie" and not (
        row.get("generational_goalie")
        or row.get("goalie_rank_reason") == "generational_goalie_exception"
        or _goalie_is_special(row)
    ):
        score *= 0.88
    if row.get("is_gem"):
        score += 1.5
    if row.get("is_transcendent") or row.get("transcendent_talent"):
        score += 25.0
    score += size_score_modifier(row)
    if row.get("size_risk_flag"):
        score -= 2.0
    return score


def compute_prospect_outcome_band(row: Dict[str, Any]) -> Dict[str, Any]:
    """Derive an anti-correlated floor/ceiling band for a prospect.

    Design goal: a high ceiling should NOT come with a high floor, and a modest ceiling
    should come with a high (reliable) floor. This creates a genuine risk/reward tradeoff so
    a safe prospect is a legitimate pick versus a boom/bust swing — especially later in the
    draft. The mechanism: outcome VOLATILITY rises with ceiling height, the projection gap
    (ceiling - current ability) and youth, and falls for older/known/steady prospects. The
    floor is then the ceiling minus a spread that widens with that volatility, so risky
    high-ceiling players fall far below their ceiling while safe players sit just under it."""
    if _row_is_transcendent(row):
        return {
            "floor_score": 99.0,
            "ceiling_score": 99.0,
            "outcome_volatility": 0.0,
            "outcome_band": "Can't Miss",
            "outcome_band_width": 0.0,
        }
    ceiling = float(row.get("potential_score") or row.get("true_potential_score") or 0)
    current = float(row.get("true_ovr") or 0)
    if ceiling <= 0:
        return {}
    gap = max(0.0, ceiling - current)
    age = int(row.get("age") or 18)
    boom = bool(row.get("is_bust_risk") or row.get("boom_bust"))
    gem = bool(row.get("is_gem"))

    # Outcome volatility (0..1): higher ceilings are inherently riskier bets.
    vol = 0.10
    vol += 0.014 * max(0.0, ceiling - 72.0)
    vol += 0.016 * gap
    if boom:
        vol += 0.20
    if age <= 17:
        vol += 0.08
    elif age >= 20:
        vol -= 0.14
    if gem:
        vol -= 0.06
    # A stable per-prospect jitter so identical inputs don't produce identical bands.
    vol += (_stable_unit("outcome_vol", str(row.get("key") or row.get("id") or "")) - 0.5) * 0.10
    vol = max(0.03, min(0.95, vol))

    rank = 0
    try:
        rank = int(row.get("rank") or 0)
    except (TypeError, ValueError):
        rank = 0
    conf = 0.0
    try:
        conf = float(row.get("scouting_confidence") or 0)
    except (TypeError, ValueError):
        conf = 0.0

    natural_floor = max(38.0, min(ceiling - 2.0, ceiling - (3.0 + vol * 18.0 + 0.08 * gap)))

    # Volatility PROPENSITY (0..1): only prospects that stack real risk signals become
    # true boom/bust — so most of the class lands in a moderate "Balanced" band rather
    # than everyone being a coin flip. A stable per-prospect jitter breaks ties.
    u = _stable_unit("boom_designate", str(row.get("key") or row.get("id") or ""))
    prop = 0.0
    if boom:
        prop += 0.55
    if row.get("character_concerns"):
        prop += 0.12
    if age <= 17:
        prop += 0.13
    elif age == 18:
        prop += 0.05
    elif age >= 20:
        prop -= 0.18
    prop += 0.18 * max(0.0, min(1.0, (gap - 14.0) / 16.0))  # only genuinely big gaps add risk
    if conf < 58:
        prop += 0.11
    elif conf >= 78:
        prop -= 0.16
    if gem:
        prop -= 0.30
    if gap < 9:
        prop -= 0.25
    prop += (u - 0.5) * 0.28
    high_variance = prop >= 0.60

    # Safe profiles: gems / clean, well-scouted, tight-gap prospects.
    is_safe = not high_variance and (
        gem or (not boom and not row.get("character_concerns") and conf >= 66 and gap < 12)
    )

    # Every pick from round 1 through 7 is drafted with the expectation that the
    # prospect will play NHL games, so every draftable-range prospect carries a
    # rank-scaled "projects to the NHL" floor: ~63 for the #1 pick, tapering toward
    # ~50 near the end of the ~7-round board (~pick 224). This guarantees drafted
    # prospects read as future NHLers instead of dead-on-arrival busts, while the
    # ceiling gap still supplies the risk/reward of who becomes a star vs. a role player.
    draft_nhl_floor = 0.0
    if rank and rank <= 224:
        draft_nhl_floor = 63.0 - (rank - 1) * (63.0 - 50.0) / 223.0

    if high_variance:
        # True boom/bust — real downside, but a drafted swing is still expected to make
        # the NHL, so it keeps a softened floor well below the safe-pick guarantee.
        boom_floor = ceiling - (15.0 + vol * 20.0)
        floor = max(42.0, min(natural_floor, boom_floor))
        if draft_nhl_floor:
            floor = max(floor, min(ceiling - 3.0, draft_nhl_floor - 8.0))
    elif is_safe:
        floor = max(natural_floor, ceiling - 9.0)
        if draft_nhl_floor:
            floor = max(floor, min(ceiling - 1.0, draft_nhl_floor + 2.0))
    else:
        # Balanced majority — a moderate NHL floor that still carries real downside
        # (neither a locked safe pick nor a coin flip).
        floor = ceiling - (10.0 + 5.0 * max(0.0, min(1.0, (gap - 10.0) / 20.0)))
        floor = min(natural_floor if natural_floor < floor else floor, floor)
        if draft_nhl_floor:
            floor = max(floor, min(ceiling - 2.0, draft_nhl_floor))

    floor = min(floor, ceiling - 1.0)
    band_width = ceiling - floor

    if boom or band_width >= 22.0:
        label = "Boom/Bust"
    elif band_width <= 9.0:
        label = "Safe Floor"
    else:
        label = "Balanced"

    return {
        "floor_score": round(floor, 1),
        "ceiling_score": round(ceiling, 1),
        "outcome_volatility": round(vol, 3),
        "outcome_band": label,
        "outcome_band_width": round(band_width, 1),
    }


def compute_ceiling_visibility(
    rank: Any,
    scout_overlay_pct: Any = 0.0,
    *,
    prospect_key: str = "",
    hidden_ceiling_pool: Optional[Any] = None,
    month: Optional[int] = None,
) -> Dict[str, Any]:
    """How readable a prospect's CEILING is, driven by draft position.

    Design goal: an early-round pick is under a national spotlight, so its ceiling is
    obvious. The deeper you go, the less attention a prospect gets, so the read on his
    ceiling fades — first to a vague range ("fogged"), then vanishes entirely ("hidden")
    leaving only the reliable floor. It is then up to the user to project the ceiling from
    production, draft-year analytics, age, size and raw attributes.

    Only ~20 true sleepers per class retain hidden ceilings past mid-season; everyone
  else naturally clears by October (week ~8) as public film accumulates.

    ``scout_overlay_pct`` is the user's OWN dedicated scouting progress on this prospect
    (0 when they haven't scouted him). Only that effort — never the ambient/public
    confidence a prospect gets just from playing games — can re-open a late prospect's
    ceiling. That way heavy late-round scouting is rewarded without every mid-round kid
    with a games-played sample auto-revealing his ceiling.

    Returns ``visibility`` (0..1), a ``state`` of ``clear``/``fogged``/``hidden`` and a
    convenience ``ceiling_hidden`` boolean.
    """
    _PUBLIC_CLEAR_RANK = 45
    _FOG_DECAY_MONTH = 10

    try:
        r = int(rank or 0)
    except (TypeError, ValueError):
        r = 0
    if r <= 0:
        r = 999
    try:
        overlay = float(scout_overlay_pct or 0.0)
    except (TypeError, ValueError):
        overlay = 0.0

    pool = set(hidden_ceiling_pool or [])
    key = str(prospect_key or "")
    in_hidden_pool = bool(key and pool and key in pool)

    # Public attention decays with draft position. Non-linear so all of round 1 stays
    # clear and the fade bites through the middle rounds (≈clear R1, fogged R2-3, hidden R4+).
    attention = max(0.0, min(1.0, (160.0 - r) / 150.0)) ** 1.3
    if r <= _PUBLIC_CLEAR_RANK:
        attention = max(attention, 0.72)

    # Non-sleeper prospects: public film clears fog by mid-season (October).
    if month is not None and int(month) >= _FOG_DECAY_MONTH and not in_hidden_pool:
        attention = max(attention, 0.58 if r <= 90 else 0.48)

    # Only the user's dedicated scouting effort re-opens a late prospect's ceiling.
    scout = max(0.0, min(1.0, (overlay - 20.0) / 70.0))
    vis = max(attention, attention * 0.35 + scout * 0.85)
    vis = max(0.0, min(1.0, vis))

    if vis >= 0.62:
        state = "clear"
    elif vis >= 0.32:
        state = "fogged"
    else:
        state = "hidden"
    return {
        "visibility": round(vis, 3),
        "state": state,
        "ceiling_hidden": state == "hidden",
        "in_hidden_ceiling_pool": in_hidden_pool,
    }


def _peak_range_max_span(rank: int, scout_pct: float = 0.0) -> float:
    """Ceiling width follows the dedicated file. An unscouting board is a wide band."""
    try:
        scout = max(0.0, min(100.0, float(scout_pct or 0.0)))
    except (TypeError, ValueError):
        scout = 0.0
    if scout >= 92.0:
        return 2.5
    if scout >= 72.0:
        return 6.0
    if scout >= 40.0:
        return 10.0
    return 16.0


def _enforce_peak_range_span(intel: Dict[str, Any], rank: int, scout_pct: float = 0.0) -> Dict[str, Any]:
    """Clamp potential/ceiling range width after other intel passes."""
    if not isinstance(intel, dict):
        return intel
    pr = dict(intel.get("potential_range") or intel.get("ceiling_range") or {})
    try:
        lo = float(pr.get("low") or 0)
        hi = float(pr.get("high") or 0)
    except (TypeError, ValueError):
        return intel
    if hi <= 0 or hi <= lo:
        return intel
    max_span = _peak_range_max_span(rank, scout_pct)
    span = hi - lo
    if span <= max_span:
        return intel
    center = (lo + hi) / 2.0
    lo = max(50.0, center - max_span * 0.48)
    hi = min(99.0, center + max_span * 0.52)
    if hi <= lo:
        hi = lo + max(1.0, max_span * 0.5)
    out = dict(intel)
    pr["low"] = round(lo, 1)
    pr["high"] = round(hi, 1)
    out["potential_range"] = pr
    cr = dict(out.get("ceiling_range") or pr)
    cr["low"] = pr["low"]
    cr["high"] = pr["high"]
    out["ceiling_range"] = cr
    visible = round((float(pr["low"]) + float(pr["high"])) / 2.0, 1)
    out["potential_score"] = round(min(99.0, visible), 1)
    out["expected_ceiling_estimate"] = out["potential_score"]
    out["uncertainty"] = round(max(1.0, float(pr["high"]) - float(pr["low"])), 1)
    return out


def fog_public_chapter_profile(
    chapter_profile: Optional[Dict[str, Any]],
    *,
    rank: Any = 999,
    scout_overlay_pct: Any = 0.0,
    ceiling_hidden: bool = False,
    seed_key: str = "",
) -> Optional[Dict[str, Any]]:
    """Hide or band chapter ratings until the user builds a real scouting file."""
    if not isinstance(chapter_profile, dict):
        return chapter_profile
    chapters = chapter_profile.get("chapters")
    if not isinstance(chapters, dict) or not chapters:
        return chapter_profile
    try:
        r = int(rank or 999)
    except (TypeError, ValueError):
        r = 999
    try:
        scout = float(scout_overlay_pct or 0.0)
    except (TypeError, ValueError):
        scout = 0.0
    if scout >= 92.0:
        return chapter_profile
    if ceiling_hidden and scout < 20.0:
        return {**chapter_profile, "chapters": {}, "fogged": True, "hidden": True}
    if r > 64 and scout < 55.0:
        return {**chapter_profile, "chapters": {}, "fogged": True, "hidden": True}
    if r > 32 and scout < 45.0:
        return {**chapter_profile, "chapters": {}, "fogged": True, "hidden": True}
    if r > 15 and scout < 35.0:
        return {**chapter_profile, "chapters": {}, "fogged": True, "hidden": True}
    band = 4 if scout >= 72 else 10 if scout < 25 else 8 if scout < 45 else 6
    if r > 32:
        band += 2
    fogged: Dict[str, Any] = {}
    for key, raw in chapters.items():
        try:
            val = float(raw)
        except (TypeError, ValueError):
            continue
        jitter = (_stable_int(100, seed_key or "ch", str(key)) % 7) - 3
        mid = val + jitter * 0.2
        fogged[str(key)] = {
            "low": int(round(max(35.0, mid - band))),
            "high": int(round(min(99.0, mid + band * 0.65))),
            "band": True,
        }
    return {**chapter_profile, "chapters": fogged, "fogged": True, "hidden": False}


def compute_public_ovr_band(
    true_ovr: float,
    scout_overlay_pct: float,
    *,
    seed_key: str = "",
    reveal_threshold: float = 72.0,
    exact_threshold: float = 92.0,
    max_span: float = OVR_BAND_MAX_HALF_SPAN,
) -> Dict[str, Any]:
    """Public OVR band. Exact only at ``exact_threshold`` (92%).

    Below that the center is a per-prospect miss, large when the file is empty
    and small once the staff has a real read. ``reveal_threshold`` (72%) is the
    strong-read mark; it narrows the band and does not print the true overall.
    The miss is symmetric around the truth so fog alone does not manufacture steals.
    """
    try:
        t = float(true_ovr or 0)
    except (TypeError, ValueError):
        t = 0.0
    try:
        scout = float(scout_overlay_pct or 0.0)
    except (TypeError, ValueError):
        scout = 0.0
    exact_at = max(float(reveal_threshold or 72.0), float(exact_threshold or 92.0))
    hsh = _stable_int(1000, seed_key or "pub", "ovr")
    unknown = max(0.0, 1.0 - min(1.0, scout / max(1.0, exact_at)))
    bias_mag = 8.0 * unknown
    public_bias = ((hsh % 21) - 10) / 10.0 * bias_mag
    center = t + public_bias
    span = max(0.4, float(max_span) * unknown)
    lo = max(35.0, center - span)
    hi = min(99.0, center + span)
    if scout >= exact_at:
        lo = hi = round(t, 1)
        center = t
        span = 0.0
    return {
        "low": round(lo, 1),
        "high": round(hi, 1),
        "spread": round(span, 1),
        "center": round(center, 1),
    }


def build_potential_intel(
    center_pot: float,
    confidence: float,
    *,
    overlay_pct: Optional[float] = None,
    include_true: bool = False,
    seed_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Scout-facing ceiling estimate built around a persistent estimated centre.

    ``center_pot`` should be the observable/consensus ceiling — NOT hidden true
    potential. When ``seed_key`` is provided the evaluation miss is deterministic
    per prospect (and per team, if the key includes a team id), so two prospects
    at the same confidence do NOT receive the identical bias. Higher confidence
    narrows the uncertainty window around that persistent centre; it does not just
    re-reveal a hidden true value.

    By default this does NOT return hidden true potential (client-safe).
    Pass include_true=True only for server-side audits / internal tooling.
    """
    conf = float(overlay_pct if overlay_pct is not None else confidence)
    conf = max(0.0, min(100.0, conf))
    # Gradual fog: higher confidence narrows band and reduces bias, never zeros uncertainty.
    gap = max(2.0, (100.0 - conf) * 0.12)
    # Persistent evaluation miss — magnitude scales with fog.
    bias_span = max(0.0, (100.0 - conf) * 0.055)
    if seed_key is not None:
        # Deterministic per-prospect/team miss (stable across process restarts).
        bias = (_stable_unit(seed_key, "pot_bias") - 0.5) * 2.0 * bias_span
    else:
        # Legacy fallback: bias derived from confidence alone.
        bias = ((int(conf * 10) % 17) - 8) * (bias_span / 8.0)

    # The estimated centre is offset from the input centre by the persistent bias
    # and only converges toward it as confidence approaches certainty.
    convergence = min(1.0, conf / 100.0)
    est_center = float(center_pot) + bias * (1.0 - convergence * 0.5)
    true_pot = est_center

    low = max(50.0, float(true_pot) - gap + bias * 0.35)
    high = min(99.0, float(true_pot) + gap * 0.55 + bias * 0.25)
    if high < low:
        low, high = high, low
    # Even at high confidence keep a small uncertainty window.
    if conf >= 90:
        low = max(50.0, min(low, float(true_pot) - 1.5))
        high = min(99.0, max(high, float(true_pot) + 1.2))
    elif conf >= 75:
        low = max(50.0, min(low, float(true_pot) - 3.5))
        high = min(99.0, max(high, float(true_pot) + 2.5))

    visible = round((low + high) / 2.0 + bias * 0.15, 1)
    visible = max(50.0, min(97.0, visible))
    out: Dict[str, Any] = {
        # User-visible / estimated fields (legacy keys preserved for frontend).
        "potential_score": visible,  # estimated expected ceiling (NOT true)
        "expected_ceiling_estimate": visible,
        "ceiling_range": {
            "low": round(low, 1),
            "high": round(high, 1),
            "confidence": round(conf, 1),
        },
        "potential_range": {
            "low": round(low, 1),
            "high": round(high, 1),
            "confidence": round(conf, 1),
        },
        "scouting_confidence": round(conf, 1),
        "uncertainty": round(max(1.0, high - low), 1),
        "intel_label": intel_label(conf),
    }
    if include_true:
        # Server-only — never attach on public draft-board serialization.
        out["true_potential_score"] = round(float(true_pot), 1)
    return out


def cap_public_peak_range_for_rank(
    intel: Dict[str, Any],
    rank: int,
    center_pot: float,
) -> Dict[str, Any]:
    """Keep lottery-board peak highs differentiated — not every top pick at 99."""
    if not isinstance(intel, dict):
        return intel
    pr = dict(intel.get("potential_range") or {})
    try:
        hi = float(pr.get("high") or 0)
        lo = float(pr.get("low") or 0)
    except (TypeError, ValueError):
        return intel
    if hi <= 0:
        return intel
    rank_n = max(0, int(rank or 0))
    if rank_n == 1:
        cap = 99.0
    elif rank_n <= 3:
        cap = 97.0
    elif rank_n <= 5:
        cap = 95.0
    elif rank_n <= 10:
        cap = 93.0
    elif rank_n <= 20:
        cap = 90.0
    else:
        cap = 99.0
    try:
        center = float(center_pot or intel.get("potential_score") or 0)
    except (TypeError, ValueError):
        center = 0.0
    if center > 0 and rank_n <= 5:
        cap = max(cap, center + 10.0)
    elif center > 0 and rank_n <= 15:
        cap = max(cap, center + 7.0)
    elif center > 0:
        cap = min(cap, center + 4.0 + max(0.0, (11 - min(rank_n or 99, 10)) * 0.35))
    if hi <= cap:
        if rank_n <= 10 and lo > 0 and (hi - lo) > (6.0 if rank_n <= 3 else 8.0):
            max_span = 6.0 if rank_n <= 3 else 8.0
            pr = dict(intel.get("potential_range") or {})
            pr["low"] = round(max(50.0, hi - max_span), 1)
            out = dict(intel)
            out["potential_range"] = pr
            cr = dict(out.get("ceiling_range") or pr)
            cr["low"] = pr["low"]
            cr["high"] = hi
            out["ceiling_range"] = cr
            visible = round((float(pr["low"]) + float(hi)) / 2.0, 1)
            out["potential_score"] = round(min(99.0, visible), 1)
            out["expected_ceiling_estimate"] = out["potential_score"]
            out["uncertainty"] = round(max(1.0, hi - float(pr["low"])), 1)
            return out
        return intel
    out = dict(intel)
    pr["high"] = round(cap, 1)
    if lo >= pr["high"]:
        pr["low"] = round(max(50.0, pr["high"] - 6.0), 1)
    out["potential_range"] = pr
    cr = dict(out.get("ceiling_range") or pr)
    cr["high"] = pr["high"]
    cr["low"] = pr["low"]
    out["ceiling_range"] = cr
    visible = round((float(pr["low"]) + float(pr["high"])) / 2.0, 1)
    out["potential_score"] = round(min(99.0, visible), 1)
    out["expected_ceiling_estimate"] = out["potential_score"]
    out["uncertainty"] = round(max(1.0, float(pr["high"]) - float(pr["low"])), 1)
    return out


def cap_reentry_dev_potential_on_player(player: Any, draft_year: int) -> None:
    """Persist the +2 re-entry potential cap on stored dev_potential, not just board rows."""
    try:
        prev_pot = getattr(player, "_pot_entering_year", None)
        if not reentry_potential_cap_applies(player, int(draft_year)):
            return
        ratings = getattr(player, "ratings", None)
        if not isinstance(ratings, dict):
            return
        try:
            pot = float(ratings.get("dev_potential") or 0)
        except (TypeError, ValueError):
            return
        cap = float(prev_pot) + 2.0
        if pot <= cap:
            return
        new_pot = int(round(cap))
        ratings["dev_potential"] = new_pot
        try:
            player.potential = new_pot / 99.0 if new_pot > 1.5 else new_pot
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)


def scouting_confidence_for_entry(
    row: Dict[str, Any],
    session: Any,
    *,
    base_conf: float,
) -> float:
    """Merge base intel with real scouting_state overlay when present."""
    pid = str(row.get("key") or "")
    overlay_pct: Optional[float] = None
    scouting = getattr(session, "scouting_state", None) or {}
    prospects = scouting.get("prospects") if isinstance(scouting, dict) else {}
    if pid and isinstance(prospects, dict):
        ov = prospects.get(pid)
        if isinstance(ov, dict) and ov.get("scouted_percentage") is not None:
            overlay_pct = float(ov["scouted_percentage"])
    if overlay_pct is not None:
        merged = float(base_conf) * 0.35 + float(overlay_pct) * 0.65
        return max(0.0, min(100.0, merged))
    return float(base_conf)


MIN_BOARD_GOALIES = 30
TARGET_BOARD_GOALIES = 36
MAX_BOARD_ENTRIES = 1000
DRAFT_ELIGIBLE_TARGET = 1000
VISIBILITY_INJECT_FROM_RANK = 96

# Soft caps — talent can still earn early slots; surplus only demotes weaker goalies.
GOALIE_TOP32_CAPS: Dict[str, int] = {
    "weak": 1,
    "normal": 2,
    "strong": 3,
    "elite": 4,
    "generational": 5,
}

GOALIE_TOP10_CAPS: Dict[str, int] = {
    "weak": 0,
    "normal": 1,
    "strong": 1,
    "elite": 2,
    "generational": 2,
}

# Floor only applies to non-special goalies after score ranking — much less punitive.
GOALIE_MIN_RANK_BY_CLASS: Dict[str, int] = {
    "weak": 40,
    "normal": 16,
    "strong": 10,
    "elite": 6,
    "generational": 3,
}

GOALIE_CLASS_BOOST: Dict[str, float] = {
    "weak": -1.5,
    "normal": 0.0,
    "strong": 1.2,
    "elite": 2.5,
    "generational": 4.5,
}


def _is_goalie_row(row: Dict[str, Any]) -> bool:
    return str(row.get("position") or "").upper() == "G"


def _true_pot(row: Dict[str, Any]) -> float:
    return float(row.get("true_potential_score") or row.get("potential_score") or 0)


def _public_pot(row: Dict[str, Any]) -> float:
    """Observable/consensus ceiling used to construct the PUBLIC board.

    Deliberately never reads true_potential_score so the public consensus can make
    realistic mistakes (miss a hidden gem, overrate a bust). True-potential is for
    audits only, not for building the public board.
    """
    return float(row.get("consensus_potential_score") or row.get("potential_score") or 0)


def _effective_draft_score(row: Dict[str, Any]) -> float:
    return float(row.get("_score", 0)) - float(row.get("_sanity_penalty", 0))


def _short_elite_exception(row: Dict[str, Any]) -> bool:
    if row.get("is_transcendent") or row.get("transcendent_talent"):
        return True
    if str(row.get("backstory_key") or "") == "undersized_skill_wizard":
        return True
    prod = float(row.get("production_adjusted_score") or 0)
    ppg = float(row.get("ppg") or row.get("points_per_game") or 0)
    if prod >= 1.35 or ppg >= 1.25:
        return True
    ovr = float(row.get("true_ovr") or 0)
    pot = _true_pot(row)
    if ovr >= 74 and pot >= 80:
        return True
    return False


def _goalie_is_special(row: Dict[str, Any], goalie_class_strength: str = "normal") -> bool:
    """Only genuine FRANCHISE-potential goalies may be first-rounders. Everyone else is
    scattered into Rounds 2-7 regardless of how strong they look.

    Deliberately keyed on the rare explicit franchise markers (generational / transcendent /
    franchise pipeline tier) rather than a raw potential threshold, because goalie potential
    scores run high and a numeric gate would let ordinary goalies flood Round 1."""
    if row.get("is_transcendent") or row.get("transcendent_talent"):
        return True
    if row.get("generational_goalie"):
        return True
    if str(row.get("pipeline_tier") or "").lower() in ("franchise", "transcendent"):
        return True
    gclass = str(goalie_class_strength or "normal").lower()
    ovr = float(row.get("true_ovr") or 0)
    pot = float(row.get("true_potential_score") or row.get("potential_score") or 0)
    if gclass in ("elite", "generational") and ovr >= 78 and pot >= 82:
        return True
    if gclass == "strong" and ovr >= 80 and pot >= 84:
        return True
    return False


def enforce_goalie_scatter_final(
    board: List[Dict[str, Any]],
    *,
    goalie_class_strength: str = "normal",
) -> List[Dict[str, Any]]:
    """No-op: board order follows enhanced draft score only."""
    return board


def _goalie_scatter_rank(row: Dict[str, Any], n: int) -> int:
    """Deterministic board rank (1-based, >=33) for a non-franchise goalie.

    Bars them from Round 1 and SPREADS them across the entire back half of the draft
    (Rounds 2-7) rather than clustering them just outside Round 1. A stronger goalie can
    reach a slightly earlier slot, but the spread stays wide so goalies don't bunch up.
    Uses true OVR for the mild talent lean because goalie potential scores run compressed-
    high (which is exactly why a potential-based gate let them flood the top)."""
    key = str(row.get("key") or row.get("id") or row.get("name") or "")
    ovr = float(row.get("true_ovr") or 0)
    talent = max(0.0, min(1.0, (ovr - 60.0) / 22.0))  # ~60 OVR -> 0, ~82+ -> 1

    span_lo = 33
    span_hi = min(int(n), 224) if n else 224
    span_hi = max(span_lo + 8, span_hi)

    # Earliest reachable slot scales with talent: an elite non-franchise goalie can reach the
    # top of Round 2; a fringe goalie starts deeper. The stable jitter then spreads them out.
    reach = span_lo + int((1.0 - talent) * 48)  # 33..81
    reach = min(reach, span_hi - 8)
    u = _stable_unit("goalie_scatter", key)
    target = reach + int(u * (span_hi - reach))
    return max(span_lo, min(span_hi, target))


def _nhl_ready_low_ceiling_exception(row: Dict[str, Any]) -> bool:
    ovr = float(row.get("true_ovr") or 0)
    prod = float(row.get("production_adjusted_score") or 0)
    pot = _true_pot(row)
    if _is_goalie_row(row) and (row.get("generational_goalie") or pot >= 88):
        return True
    if ovr >= 74 and prod >= 1.0:
        return True
    if ovr >= 72 and pot >= 58:
        return True
    return False


def _ranking_violation_reason(row: Dict[str, Any], rank: int) -> Optional[str]:
    pot = _true_pot(row)
    ovr = float(row.get("true_ovr") or 0)
    pos = str(row.get("position") or "").upper()
    float(row.get("production_adjusted_score") or 0)
    h = int(row.get("height_cm") or 0)

    if rank <= 10 and pos not in ("G", "D", "LD", "RD", "LHD", "RHD"):
        if 0 < h < 176 and not _short_elite_exception(row):
            return "short_top10_demoted"

    # Round 1 includes real misses. A late first-rounder can sit in the low
    # 70s of potential. Only an empty card — low ceiling and low ability —
    # gets pushed down the board.
    if rank <= 5 and pot < 74 and ovr < 70:
        return "low_ceiling_demoted"
    if rank <= 10 and pot < 70 and ovr < 66:
        return "low_ceiling_demoted"
    if rank <= 20 and pot < 66 and ovr < 63:
        return "low_ceiling_demoted"
    if rank <= 32 and pot < 58:
        return "low_ceiling_demoted"
    if rank <= 32 and pot < 62 and ovr < 60:
        if _nhl_ready_low_ceiling_exception(row):
            return None
        return "low_ceiling_demoted"
    if rank <= 40 and pot <= 56:
        if _nhl_ready_low_ceiling_exception(row):
            return None
        return "low_ceiling_demoted"
    if rank <= 64 and pot <= 50:
        return "low_ceiling_demoted"
    return None


def _demote_row_to_min_rank(
    prospects: List[Dict[str, Any]],
    index: int,
    min_rank: int,
    *,
    reason: str,
    penalty_floor: float = 40.0,
) -> None:
    """Move a row to at least ``min_rank`` (1-based) on the board."""
    if index < 0 or index >= len(prospects):
        return
    row = prospects.pop(index)
    row["ranking_reason"] = reason
    row["ranking_flag"] = reason
    target_idx = min(len(prospects), max(0, int(min_rank) - 1))
    if target_idx > 0:
        anchor = _effective_draft_score(prospects[target_idx - 1])
    elif prospects:
        anchor = _effective_draft_score(prospects[-1])
    else:
        anchor = 0.0
    needed = float(row.get("_score", 0)) - anchor + 2.5
    row["_sanity_penalty"] = max(float(row.get("_sanity_penalty", 0)), penalty_floor, needed)
    prospects.insert(target_idx, row)


def apply_hard_ranking_floor_pass(prospects: List[Dict[str, Any]]) -> None:
    """Hard demotion pass — violators in top 64 are moved down the board."""
    if not prospects:
        return

    prospects.sort(key=lambda r: -_effective_draft_score(r))
    guard = 0
    max_moves = max(256, len(prospects) * 2)
    while guard < max_moves:
        guard += 1
        moved = False
        scan_limit = min(96, len(prospects))
        for i in range(scan_limit):
            row = prospects[i]
            rank = i + 1
            reason = _ranking_violation_reason(row, rank)
            if not reason:
                continue
            pot = _true_pot(row)
            if rank <= 32 and pot < 60:
                target = 68
                floor_penalty = 72.0
            elif rank <= 32 and pot < 64:
                target = 48
                floor_penalty = 58.0
            elif rank <= 20 and pot < 70:
                target = 28
                floor_penalty = 52.0
            elif rank <= 10:
                target = 18
                floor_penalty = 48.0
            else:
                target = 40
                floor_penalty = 44.0
            _demote_row_to_min_rank(
                prospects, i, target, reason=reason, penalty_floor=floor_penalty
            )
            moved = True
            break
        if not moved:
            break

    prospects.sort(key=lambda r: -_effective_draft_score(r))


def apply_potential_band_enforcement(
    prospects: List[Dict[str, Any]],
    *,
    band_size: int = 32,
) -> None:
    """Reserve the top band for prospects that pass potential floor checks."""
    if not prospects:
        return

    prospects.sort(key=lambda r: -_effective_draft_score(r))
    # Gate on OBSERVABLE consensus potential, not hidden true potential, so the
    # public board is allowed to be wrong about a prospect's real ceiling.
    eligible = [
        r for r in prospects
        if _public_pot(r) >= 60 or _nhl_ready_low_ceiling_exception(r)
    ]
    eligible.sort(key=lambda r: -_effective_draft_score(r))

    head: List[Dict[str, Any]] = []
    deferred: List[Dict[str, Any]] = []
    for row in eligible:
        if len(head) >= band_size:
            deferred.append(row)
            continue
        rank = len(head) + 1
        reason = _ranking_violation_reason(row, rank)
        if reason:
            row["ranking_reason"] = reason
            row["ranking_flag"] = reason
            deferred.append(row)
        else:
            head.append(row)

    guard = 0
    while len(head) < band_size and deferred and guard < band_size * 4:
        guard += 1
        deferred.sort(key=lambda r: (-_public_pot(r), -_effective_draft_score(r)))
        progress = False
        remaining: List[Dict[str, Any]] = []
        for row in deferred:
            if len(head) >= band_size:
                remaining.append(row)
                continue
            rank = len(head) + 1
            reason = _ranking_violation_reason(row, rank)
            if reason:
                row["ranking_reason"] = reason
                row["ranking_flag"] = reason
                remaining.append(row)
            else:
                head.append(row)
                progress = True
        if not progress:
            break
        deferred = remaining

    used = {id(r) for r in head}
    still_out: List[Dict[str, Any]] = []
    for row in prospects:
        if id(row) in used:
            continue
        if _public_pot(row) < 60 and not _nhl_ready_low_ceiling_exception(row):
            row["ranking_reason"] = "low_ceiling_demoted"
            row["ranking_flag"] = "low_ceiling_demoted"
        still_out.append(row)
    still_out.sort(key=lambda r: -_effective_draft_score(r))
    prospects[:] = head + still_out


def apply_ranking_sanity_pass(prospects: List[Dict[str, Any]]) -> None:
    """Canonical ranking guardrail — delegates to hard floor pass."""
    apply_hard_ranking_floor_pass(prospects)


def apply_goalie_class_rank_caps(
    prospects: List[Dict[str, Any]],
    *,
    goalie_class_strength: str = "normal",
    preserve_order: bool = False,
) -> None:
    """No-op: goalie round placement is earned via ``apply_goalie_ranking_adjustments`` score."""
    return


def enforce_first_round_draft_age(board: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Kept so older callers still resolve. Age is scored, not used to rebuild the board.

    A hard pass used to pull every 19-year-old out of round 1 and stack them at
    pick 33. The score multiplier in compute_enhanced_draft_score does that job
    now, so an elite 19-year-old can still land late in the first round.
    """
    return board


def compose_live_draft_board(
    prospects: List[Dict[str, Any]],
    *,
    max_entries: int = MAX_BOARD_ENTRIES,
    min_goalies: int = MIN_BOARD_GOALIES,
    target_goalies: int = TARGET_BOARD_GOALIES,
    visibility_inject_from_rank: int = VISIBILITY_INJECT_FROM_RANK,
) -> List[Dict[str, Any]]:
    """Earned ranking first; inject omitted goalies into the board tail for visibility."""
    if not prospects:
        return []

    for row in prospects:
        if not _is_goalie_row(row):
            continue
        if row.get("generational_goalie"):
            row.setdefault("goalie_rank_reason", "generational_goalie_exception")
        elif row.get("goalie_rank_reason") in ("goalie_class_rank_cap", "goalie_visibility_injected"):
            pass
        elif _goalie_is_special(row):
            row.setdefault("goalie_rank_reason", "elite_goalie_exception")
        else:
            row.setdefault("goalie_rank_reason", "goalie_score_earned")

    board = list(prospects[:max_entries])
    board_keys = {str(r.get("key")) for r in board if r.get("key")}

    goalies_on = sum(1 for r in board if _is_goalie_row(r))
    omitted_preview = [
        r for r in prospects
        if _is_goalie_row(r) and str(r.get("key")) not in board_keys
    ]
    need = max(0, min_goalies - goalies_on)
    need = min(len(omitted_preview), max(need, target_goalies - goalies_on))
    if need > 0:
        omitted = omitted_preview
        omitted.sort(key=lambda r: -_effective_draft_score(r))
        tail_start = max(0, int(visibility_inject_from_rank) - 1)

        for goalie in omitted[:need]:
            goalie["goalie_rank_reason"] = "goalie_visibility_injected"
            goalie["_visibility_injected"] = True
            tail_indices = [
                i for i in range(tail_start, len(board))
                if not _is_goalie_row(board[i])
            ]
            if not tail_indices:
                tail_indices = [
                    i for i in range(len(board) - 1, tail_start - 1, -1)
                    if not _is_goalie_row(board[i])
                ]
            if not tail_indices:
                break
            victim_idx = min(tail_indices, key=lambda i: _effective_draft_score(board[i]))
            old_key = str(board[victim_idx].get("key") or "")
            if old_key in board_keys:
                board_keys.discard(old_key)
            board[victim_idx] = goalie
            board_keys.add(str(goalie.get("key") or ""))

    tail_start = max(0, int(visibility_inject_from_rank) - 1)
    if any(r.get("_visibility_injected") for r in board[tail_start:]):
        tail = board[tail_start:]
        tail.sort(key=lambda r: -_effective_draft_score(r))
        board[tail_start:] = tail
    return board[:max_entries]


def collect_goalie_pipeline_stats(
    league: Any,
    *,
    age_max: int = 20,
    pos_fn: Any = None,
) -> Dict[str, int]:
    """Debug counters for goalie loss across the dev-league pipeline."""
    stats = {
        "total_dev_players": 0,
        "total_dev_goalies": 0,
        "draft_eligible_dev_goalies": 0,
        "goalies_with_ratings": 0,
        "goalies_with_potential": 0,
    }
    for block in getattr(league, "development_leagues", None) or []:
        for tm in block.get("teams") or []:
            for p in tm.get("players") or []:
                stats["total_dev_players"] += 1
                pos = str(pos_fn(p) if pos_fn else getattr(getattr(p, "identity", None), "position", "") or "")
                if pos.upper() != "G":
                    continue
                stats["total_dev_goalies"] += 1
                ident = getattr(p, "identity", None)
                age = int(getattr(ident, "age", 99) or 99) if ident else 99
                if age > age_max:
                    continue
                stats["draft_eligible_dev_goalies"] += 1
                ratings = getattr(p, "ratings", None) or {}
                if ratings:
                    stats["goalies_with_ratings"] += 1
                pot = ratings.get("dev_potential") if isinstance(ratings, dict) else None
                if pot and float(pot) > 0:
                    stats["goalies_with_potential"] += 1
    return stats


def backfill_draft_eligible_goalies(league: Any, rng: Any, needed: int) -> int:
    """Spawn real goalie Player objects into dev leagues when the pool is thin."""
    if needed <= 0 or league is None:
        return 0

    from app.sim_engine.entities.player import Position
    from app.sim_engine.league_hierarchy_bootstrap import _set_assignment, _spawn_player, set_spawn_as_of_year

    set_spawn_as_of_year(getattr(league, "season_start_year", None) or getattr(league, "season_year", None))

    dev = list(getattr(league, "development_leagues", None) or [])
    if not dev:
        return 0

    league_players = list(getattr(league, "players", None) or [])
    used_names: set = set()
    for p in league_players:
        ident = getattr(p, "identity", None)
        nm = str(getattr(ident, "name", "") or "")
        if nm:
            used_names.add(nm)

    # Collect every (block, team) target across ALL development leagues so goalies
    # are distributed instead of piling onto one junior club.
    targets: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    for block in dev:
        for team in (block.get("teams") or []):
            targets.append((block, team))
    if not targets:
        return 0

    def _goalie_count(team: Dict[str, Any]) -> int:
        return sum(
            1 for p in (team.get("players") or [])
            if str(getattr(getattr(p, "identity", None), "position", "")).endswith("G")
        )

    def _tier_and_pot() -> Tuple[str, int]:
        # Normal class-strength distribution — most are depth/mid, few are top.
        roll = int(rng.randint(1, 100))
        if roll <= 8:
            return "top", int(rng.randint(82, 90))
        if roll <= 30:
            return "high", int(rng.randint(76, 84))
        if roll <= 65:
            return "mid", int(rng.randint(70, 78))
        return "depth", int(rng.randint(64, 74))

    created = 0
    for _ in range(needed):
        # Always fill the currently-thinnest team so goalies spread evenly.
        block, target_team = min(targets, key=lambda bt: _goalie_count(bt[1]))
        code = str(block.get("league_code") or "CHL_OHL")
        club = str(target_team.get("name") or "Backfill")
        tid = str(target_team.get("team_id") or "")
        roster = list(target_team.get("players") or [])

        p = _spawn_player(
            rng,
            pos=Position.G,
            ovr_lo=0.54,
            ovr_hi=0.66,
            age_lo=17,
            age_hi=18,
            used_names=used_names,
            league_players=league_players,
            pool_context="junior",
            league_code=code,
        )
        tier, pot = _tier_and_pot()
        p.ratings["dev_potential"] = pot
        setattr(p, "pipeline_tier", tier)
        p.context.current_team_id = tid
        _set_assignment(p, level="junior", league_code=code, club=club)
        try:
            from app.sim_engine.generation.prospect_league_scoring import initialize_prospect_season

            initialize_prospect_season(p, code, rng=rng)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        roster.append(p)
        target_team["players"] = roster
        created += 1

    league.development_leagues = dev
    league.players = league_players
    return created


_REENTRY_LEAGUES = {
    "NCAA", "SHL", "LIIGA", "KHL", "NL", "DEL", "EXTRALIGA",
    "HOCKEYALLSVENSKAN", "MESTIS", "SL", "CZECH", "SWISS",
}


def dob_first_draft_eligible_year(player: Any, draft_year: int) -> Optional[int]:
    """First draft he can go in: the year he is 18 on Sept 15 (from his birth date)."""
    try:
        from services.season_carryover import _age_on_sept15

        age = _age_on_sept15(player, int(draft_year))
    except Exception:
        age = None
    if age is None:
        return None
    return int(draft_year) - (int(age) - 18)


def draft_day_age(player: Any, draft_year: int) -> Optional[int]:
    """Age on draft day (late June). A late-birthday first-year reads 17 here."""
    ident = getattr(player, "identity", None)
    try:
        by = int(getattr(ident, "birth_year", 0) or getattr(player, "birth_year", 0) or 0)
        bm = int(getattr(ident, "birth_month", 0) or 0)
        bd = int(getattr(ident, "birth_day", 0) or 0)
    except (TypeError, ValueError):
        return None
    bdate = str(getattr(player, "birth_date", "") or "")
    if bdate[:4].isdigit():
        parts = [x for x in bdate.split("-")[:3] if x.isdigit()]
        if len(parts) == 3:
            by, bm, bd = int(parts[0]), int(parts[1]), int(parts[2])
    if by <= 0:
        return None
    age = int(draft_year) - by
    if bm and (bm, bd or 1) > (6, 27):
        age -= 1
    return age


def reentry_potential_cap_applies(player: Any, draft_year: int) -> bool:
    """He was on an earlier board while eligible, so his potential can only creep +2.

    The year he was a 17-year-old (not yet eligible) does not count. Stamping that
    year as his first eligible one capped every true first-year at last year's
    unshaped ~45-60 potential once the class was shaped: the year-2 draft collapsed.
    """
    dy = int(draft_year)
    if int(getattr(player, "_overage_bloom_year", 0) or 0) == dy:
        return False
    first = dob_first_draft_eligible_year(player, dy)
    if first is None:
        first = getattr(player, "first_draft_eligible_year", None)
    prev_board_year = int(getattr(player, "_pot_board_year", 0) or 0)
    return bool(
        isinstance(first, int)
        and first < dy
        and prev_board_year
        and prev_board_year != dy
        and prev_board_year >= first
        and getattr(player, "_pot_entering_year", None) is not None
    )


def player_on_draft_board(player: Any, league_code: str, age: int, draft_year: int = 0) -> bool:
    """Sept-15 age 18–20 on the board; European / NCAA late bloomers up to 23; not passed over.

    Eligibility is 18 by Sept 15 of the draft year (a June-born 17-year-old is in;
    a 17-year-old on Sept 15 is next year's class). North American players get
    their first draft plus two more; Europeans and NCAA players stay eligible
    into their early 20s.
    """
    if bool(getattr(player, "passed_over_draft", False)):
        return False
    if age < 18:
        return False
    code = str(league_code or "").upper()
    reentry = code == "NCAA" or code in _REENTRY_LEAGUES or "EURO" in code or code.startswith("EU_J")
    if code == "NCAA":
        if age > 22:
            return False
    elif reentry:
        if age > 23:
            return False
    elif age > 20:
        return False
    year = int(draft_year or 0)
    if year > 0:
        first = dob_first_draft_eligible_year(player, year)
        if first is None:
            first = getattr(player, "first_draft_eligible_year", None)
            if not isinstance(first, int) or first <= 0:
                first = year
        if getattr(player, "first_draft_eligible_year", None) != first:
            try:
                setattr(player, "first_draft_eligible_year", int(first))
            except Exception:
                pass
        if year - int(first) > 2 and not reentry:
            return False
    return True


def count_draft_eligible_players(league: Any) -> int:
    """Players who belong on this year's draft board."""
    year = int(getattr(league, "season_year", 0) or getattr(league, "current_season", 0) or 0)
    n = 0
    for block in getattr(league, "development_leagues", None) or []:
        code = str(block.get("league_code") or "")
        for tm in block.get("teams") or []:
            for p in tm.get("players") or []:
                if getattr(p, "retired", False) or getattr(p, "drafted", False):
                    continue
                if str(
                    getattr(p, "nhl_rights_team_id", None)
                    or getattr(p, "rights_team_id", None)
                    or getattr(p, "drafted_by", None)
                    or ""
                ).strip():
                    continue
                ident = getattr(p, "identity", None)
                age = int(getattr(ident, "age", 99) or 99) if ident else 99
                try:
                    from services.season_carryover import _age_on_sept15
                    sept = _age_on_sept15(p, year) if year else None
                    if sept:
                        age = int(sept)
                except Exception:
                    pass
                if player_on_draft_board(p, code, age, year) and getattr(p, "id", None):
                    n += 1
    return n


def backfill_draft_eligible_skaters(league: Any, rng: Any, needed: int) -> int:
    """Spawn draft-age skaters until the eligible pool reaches the board target."""
    if needed <= 0 or league is None:
        return 0
    from app.sim_engine.entities.player import Position
    from app.sim_engine.league_hierarchy_bootstrap import _set_assignment, _spawn_player, set_spawn_as_of_year

    set_spawn_as_of_year(getattr(league, "season_start_year", None) or getattr(league, "season_year", None))
    dev = list(getattr(league, "development_leagues", None) or [])
    if not dev:
        return 0
    league_players = list(getattr(league, "players", None) or [])
    used_names: set = set()
    for p in league_players:
        ident = getattr(p, "identity", None)
        nm = str(getattr(ident, "name", "") or "")
        if nm:
            used_names.add(nm)
    targets: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    for block in dev:
        for team in (block.get("teams") or []):
            targets.append((block, team))
    if not targets:
        return 0
    positions = (Position.C, Position.LW, Position.RW, Position.D, Position.C, Position.LW)
    created = 0
    for i in range(int(needed)):
        block, target_team = targets[i % len(targets)]
        code = str(block.get("league_code") or "CHL_OHL")
        club = str(target_team.get("name") or "Backfill")
        tid = str(target_team.get("team_id") or "")
        roster = list(target_team.get("players") or [])
        p = _spawn_player(
            rng,
            pos=positions[i % len(positions)],
            ovr_lo=0.56,
            ovr_hi=0.68,
            age_lo=17,
            age_hi=18,
            used_names=used_names,
            league_players=league_players,
            pool_context="junior",
            league_code=code,
        )
        if not isinstance(getattr(p, "ratings", None), dict):
            p.ratings = {}
        tier = "round5_7" if i % 3 else "round3_4"
        p.ratings["dev_potential"] = int(rng.randint(70, 80) if tier == "round5_7" else rng.randint(75, 84))
        setattr(p, "pipeline_tier", tier)
        p.context.current_team_id = tid
        _set_assignment(p, level="junior", league_code=code, club=club)
        roster.append(p)
        target_team["players"] = roster
        created += 1
    league.development_leagues = dev
    league.players = league_players
    return created


def calculate_prospect_eta(
    row: Mapping[str, Any],
    *,
    final_rank: Optional[int] = None,
) -> Dict[str, Any]:
    """Canonical ETA helper — used by draft board rows and prospect profiles."""
    rank = int(final_rank if final_rank is not None else row.get("rank") or 99)
    ovr = float(row.get("true_ovr") or 0)
    pos = str(row.get("position") or "").upper()
    pot = _true_pot(row)
    age = int(row.get("age") or 18)
    is_goalie = pos == "G"
    is_transcendent = bool(row.get("is_transcendent") or row.get("transcendent_talent"))
    code = str(row.get("league_code") or "").upper()

    if ovr <= 0:
        return {"label": "Unknown", "years": 4, "confidence": 40.0}

    # Underagers are never NHL-ready no matter how inflated current ability looks.
    if age <= 16:
        return {"label": "3Y", "years": 3, "confidence": 58.0}

    # NHL-readiness is driven by CURRENT ability. Elite draft position and high
    # ceiling raise confidence and modestly shorten timelines, but never declare a
    # raw prospect NHL-ready on rank/potential alone.
    if is_transcendent and ovr >= 68 and not is_goalie and age >= 18:
        return {"label": "Now", "years": 0, "confidence": 90.0}

    if not is_goalie and rank <= 10:
        # True NHL-ready ability can arrive immediately even as a top pick —
        # but not before draft-eligible age 18.
        if ovr >= 76 and age >= 18:
            return {"label": "Now", "years": 0, "confidence": 88.0}
        if ovr >= 70:
            return {"label": "1Y", "years": 1, "confidence": 82.0}
        if ovr >= 64 and pot >= 76:
            return {"label": "1Y", "years": 1, "confidence": 78.0}
        if ovr >= 60:
            return {"label": "2Y", "years": 2, "confidence": 76.0}
        if ovr >= 54:
            return {"label": "3Y", "years": 3, "confidence": 70.0}
        # High pick, but current ability is raw — long-term project.
        return {"label": "4Y+", "years": 4, "confidence": 62.0}

    if not is_goalie and rank <= 32:
        if ovr >= 70:
            return {"label": "1Y", "years": 1, "confidence": 76.0}
        if ovr >= 64:
            return {"label": "2Y", "years": 2, "confidence": 72.0}
        if ovr >= 58:
            return {"label": "3Y", "years": 3, "confidence": 68.0}
        return {"label": "4Y+", "years": 4, "confidence": 62.0}

    readiness = ovr
    if is_goalie:
        readiness -= 6.0
        if row.get("generational_goalie") or pot >= 90:
            readiness += 8.0
        elif pot >= 84:
            readiness += 4.0
        if rank <= 15 and pot >= 88:
            return {"label": "1Y", "years": 1, "confidence": 74.0}
        if rank <= 32 and pot >= 84:
            return {"label": "2Y", "years": 2, "confidence": 70.0}

    if (code.startswith("EU_") and "EU_J" not in code) or code in (
        "SHL", "LIIGA", "KHL", "NL", "DEL", "CZE", "SVK", "EUROPE_PRO"
    ):
        readiness += 3.0
    if age >= 20:
        readiness += 2.0
    elif age <= 18 and rank <= 32:
        readiness -= 1.0

    if readiness >= 76 and age >= 18:
        years, label = 0, "Now"
    elif readiness >= 76:
        years, label = 1, "1Y"
    elif readiness >= 70:
        years, label = 1, "1Y"
    elif readiness >= 64:
        years, label = 2, "2Y"
    elif readiness >= 58:
        years, label = 3, "3Y"
    else:
        years, label = 4, "4Y+"

    conf = 55.0
    if rank <= 10:
        conf = 80.0
    elif rank <= 32:
        conf = 70.0
    return {"label": label, "years": years, "confidence": round(conf, 1)}


def apply_goalie_ranking_adjustments(
    prospects: List[Dict[str, Any]],
    *,
    goalie_class_boost: float,
    generational_cut: float,
    goalie_class_strength: str = "normal",
) -> None:
    gclass = str(goalie_class_strength or "normal").lower()
    # generational_cut is the enhanced-draft-SCORE threshold for the generational
    # tier (a score percentile computed by the caller). A goalie whose own draft
    # score clears it qualifies for the top-band exception even without the
    # generational_goalie flag.
    gen_cut = float(generational_cut) if generational_cut else None
    # Goalie draft scores came out on a lower scale than skaters', so even the best
    # goalie in a class fell past round 7. Re-anchor each goalie to the skater score
    # at the same potential percentile, so talent — not position — sets the slot.
    try:
        skaters = [r for r in prospects if not _is_goalie_row(r)]
        goalies = [r for r in prospects if _is_goalie_row(r)]
        if skaters and goalies:
            sk_pairs = sorted(((_true_pot(r), float(r.get("_score", 0))) for r in skaters), key=lambda t: t[0])
            sk_pots = [t[0] for t in sk_pairs]
            sk_scores = sorted(t[1] for t in sk_pairs)
            import bisect

            for g in goalies:
                gp = _true_pot(g)
                pct = bisect.bisect_left(sk_pots, gp) / max(1, len(sk_pots))
                idx = min(len(sk_scores) - 1, max(0, int(pct * len(sk_scores))))
                peer = sk_scores[idx] - 0.6  # small scarcity discount
                if peer > float(g.get("_score", 0)):
                    g["_score"] = peer
    except Exception:
        pass
    for row in prospects:
        row["_goalie_penalized"] = False
        if not _is_goalie_row(row):
            continue
        pot = _true_pot(row)
        score = float(row.get("_score", 0))
        clears_gen_cut = gen_cut is not None and score >= gen_cut
        if row.get("generational_goalie") or clears_gen_cut:
            row["goalie_rank_reason"] = "generational_goalie_exception"
            row["_score"] = score + min(3.5, max(0.0, goalie_class_boost) + 1.5)
            continue
        if (
            gclass in ("elite", "generational")
            and pot >= 90
            and (row.get("pipeline_tier") in ("elite", "franchise") or row.get("generational_goalie"))
        ):
            row["goalie_rank_reason"] = "elite_goalie_exception"
            row["_score"] = score + min(2.0, max(0.0, goalie_class_boost) + 0.5)
            continue
        if pot >= 86 and gclass == "strong" and goalie_class_boost >= 1.0 and row.get("pipeline_tier") in ("elite", "top"):
            row["_score"] = score + 0.5
            continue
        # Goalie-specific pipeline: mild positional scarcity adjustment only.
        # Strong goalies must be able to land R1–R3 from talent, not artificial demotion.
        ovr = float(row.get("true_ovr") or 0)
        if pot >= 84 or ovr >= 72:
            row["goalie_rank_reason"] = "goalie_score_earned"
            row["_score"] = score + min(1.5, max(0.0, goalie_class_boost) * 0.35)
            continue
        if pot >= 78 or ovr >= 68:
            row["goalie_rank_reason"] = "goalie_score_earned"
            # Tiny scarcity nudge — not a late-round exile.
            row["_score"] = score - max(0.4, 1.2 - max(0.0, goalie_class_boost) * 0.25)
            row["_goalie_penalized"] = True
            continue
        base_penalty = {
            "weak": 2.4,
            "normal": 1.8,
            "strong": 1.2,
            "elite": 0.6,
            "generational": 0.3,
        }.get(gclass, 1.8)
        penalty = base_penalty - min(0.8, max(0.0, goalie_class_boost) * 0.15)
        row["_score"] = score - max(0.2, penalty)
        row["_goalie_penalized"] = True
        row["goalie_rank_reason"] = "goalie_scarcity_nudge"


def pick_transcendent_backstory(rng: Any, *, key: str = "") -> Dict[str, Any]:
    if key and key in ORIGIN_STORY_BY_KEY:
        story = dict(ORIGIN_STORY_BY_KEY[key])
    else:
        idx = int(getattr(rng, "randrange", lambda a, b: 0)(0, len(TRANSCENDENT_BACKSTORIES)))
        story = dict(TRANSCENDENT_BACKSTORIES[idx % len(TRANSCENDENT_BACKSTORIES)])
    block = {
        "key": story["key"],
        "title": story["title"],
        "summary": story["summary"],
        "traits": list(story.get("traits") or []),
        "full_text": story.get("full_text") or story["summary"],
    }
    return {"origin_story": block, **story}


def transcendent_profile_flags() -> Dict[str, Any]:
    return {
        "is_transcendent": True,
        "transcendent_talent": True,
        "aura_tier": "gold",
        "draft_hype_tier": "mythic",
        "tank_target": True,
        "storyline_priority": "legendary",
        "special_fx": {
            "halo": True,
            "screen_shake": True,
            "music": "boss",
            "intensity": 100,
        },
    }


def log_draft_class_audit(prospects: List[Dict[str, Any]], *, label: str = "") -> Dict[str, Any]:
    goalies = [p for p in prospects if str(p.get("position") or "").upper() == "G"]
    top_g = min((i + 1 for i, p in enumerate(prospects) if str(p.get("position") or "").upper() == "G"), default=0)
    transcendent = [p for p in prospects if p.get("is_transcendent")]
    top32_pot = [float(p.get("true_potential_score") or p.get("potential_score") or 0) for p in prospects[:32]]
    short_top10 = [
        p for i, p in enumerate(prospects[:10])
        if int(p.get("height_cm") or 0) in range(170, 176)
        and str(p.get("position") or "").upper() not in ("G", "D", "LD", "RD")
    ]
    audit = {
        "label": label,
        "total": len(prospects),
        "goalie_count": len(goalies),
        "top_goalie_rank": top_g,
        "transcendent_count": len(transcendent),
        "top32_pot_min": min(top32_pot) if top32_pot else 0,
        "top32_pot_avg": round(sum(top32_pot) / max(1, len(top32_pot)), 1),
        "top32_low_pot": [
            {"rank": i + 1, "pot": float(p.get("potential_score") or 0), "name": p.get("name")}
            for i, p in enumerate(prospects[:32])
            if float(p.get("potential_score") or 0) < 65
        ],
        "short_top10": len(short_top10),
    }
    logger.info("DRAFT_AUDIT %s", audit)
    return audit


def compute_tank_pressure_for_team(
    team: Any,
    *,
    transcendent_present: bool,
    owns_own_first: bool = True,
    pick_ownership_reason: str = "owns_own_first",
    owns_protected_first: bool = False,
) -> Dict[str, Any]:
    base = {
        "tank_pressure": 0,
        "tank_mode": "none",
        "owns_own_first": bool(owns_own_first),
        "pick_ownership_reason": str(pick_ownership_reason or "unknown"),
        "lottery_pick_intent": "none",
        "is_contender": False,
    }
    if not transcendent_present:
        return base

    strength = getattr(team, "_tank_strength", None)
    if isinstance(strength, dict) and "is_contender" in strength:
        contender = bool(strength.get("is_contender"))
        gap = float(strength.get("playoff_gap_pts") or 0.0)
        rank = int(strength.get("strength_rank") or 16)
    else:
        status = str(getattr(team, "team_status", "") or getattr(team, "strategy", "") or "").lower()
        if "playoff" in status or "contend" in status:
            contender, gap, rank = True, -8.0, 3
        elif "rebuild" in status or "tank" in status:
            contender, gap, rank = False, 20.0, 30
        elif "middling" in status or "collapse" in status:
            contender, gap, rank = False, 8.0, 18
        else:
            contender, gap, rank = False, 6.0, 16

    base["is_contender"] = bool(contender)
    base["strength_rank"] = int(rank)
    base["playoff_gap_pts"] = round(float(gap), 1)
    if contender:
        base["tank_pressure"] = 12
        base["tank_mode"] = "none"
        return base

    # Every non-contender is at least a seller. Distance from the playoff line raises it.
    pressure = 62.0 + min(33.0, max(0.0, gap) * 0.9 + max(0, rank - 8) * 0.7)
    pressure = int(min(95, max(62, round(pressure))))
    far = gap >= 10.0 or rank >= 22
    intent = "hold"
    if owns_own_first and not owns_protected_first and far:
        mode = "hard_tank"
        pressure = max(pressure, 90)
    else:
        mode = "seller"
        pressure = max(70, pressure)
        if not owns_own_first:
            pressure = min(pressure, 88)
            intent = "buy"
        elif owns_protected_first:
            pressure = min(pressure, 82)
    base["tank_pressure"] = int(pressure)
    base["tank_mode"] = mode
    base["lottery_pick_intent"] = intent
    return base


def transcendent_storyline_event(prospect_row: Dict[str, Any]) -> Dict[str, Any]:
    name = str(prospect_row.get("name") or "Unknown")
    origin = prospect_row.get("origin_story") if isinstance(prospect_row.get("origin_story"), dict) else {}
    headlines = [
        "The Tank War Begins",
        "A Once-in-a-Lifetime Prospect Has Arrived",
        f"Scouts Call {name} the Best Kid in a Generation",
        "The Lottery Just Became the Season",
    ]
    h = _stable_int(len(headlines), prospect_row.get("key") or name, prospect_row.get("draft_year") or "")
    return {
        "type": "TRANSCENDENT_DRAFT_PROSPECT",
        "severity": "legendary",
        "priority": "LEGENDARY",
        "prospect_id": str(prospect_row.get("key") or ""),
        "headline": headlines[h],
        "players": [name],
        "origin_story": origin,
        "effects": {
            "tanking_pressure": 95,
            "trade_market_heat": 80,
            "lottery_hype": 100,
        },
    }


def validate_rating_scale_value(value: Any) -> Dict[str, Any]:
    """Flag malformed rating values without rewriting datasets."""
    try:
        from app.sim_engine.entities.player import normalize_rating, display_rating

        n = normalize_rating(value)
        return {"ok": True, "normalized_01": n, "display_99": display_rating(n), "raw": value}
    except Exception as exc:
        return {"ok": False, "error": str(exc), "raw": value}


def validate_prospect_rating_distributions(entries: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Deterministic distribution diagnostics on current fixture/board rows (no sim)."""
    flags: List[str] = []
    ovrs: List[float] = []
    expected: List[float] = []
    maximum: List[float] = []
    gaps: List[float] = []
    goalie_n = 0
    for row in entries or []:
        try:
            o = float(row.get("current_ovr_estimate") or row.get("true_ovr") or 0)
            e = float(row.get("expected_ceiling_estimate") or row.get("potential_score") or 0)
            m = float(row.get("maximum_ceiling_estimate") or e)
        except (TypeError, ValueError):
            flags.append(f"malformed_row:{row.get('key')}")
            continue
        if str(row.get("position") or "").upper() == "G":
            goalie_n += 1
        if o > 0:
            ovrs.append(o)
        if e > 0:
            expected.append(e)
        if m > 0:
            maximum.append(m)
        if e > 0 and o > 0:
            gaps.append(e - o)
        if e > 0 and m > 0 and e > m + 0.5:
            flags.append(f"expected_gt_maximum:{row.get('key')}")
        if o > 0 and m > 0 and o > m + 1.0 and not row.get("decline_state"):
            flags.append(f"above_maximum_ceiling:{row.get('key')}")
        if "true_potential_score" in row:
            flags.append(f"true_potential_leak:{row.get('key')}")

    def _avg(xs: List[float]) -> Optional[float]:
        return round(sum(xs) / len(xs), 2) if xs else None

    if ovrs and _avg(ovrs) and float(_avg(ovrs) or 0) > 78:
        flags.append("prospect_ovr_mean_high")
    if expected and _avg(expected) and float(_avg(expected) or 0) > 88:
        flags.append("expected_ceiling_mean_high")
    if gaps and _avg(gaps) and float(_avg(gaps) or 0) > 18:
        flags.append("avg_gap_very_large")

    return {
        "n": len(entries or []),
        "goalie_n": goalie_n,
        "ovr_mean": _avg(ovrs),
        "expected_ceiling_mean": _avg(expected),
        "maximum_ceiling_mean": _avg(maximum),
        "gap_mean": _avg(gaps),
        "flags": flags[:80],
        "ok": len(flags) == 0,
    }


# Any of these keys (or a leading underscore) leaks hidden truth / engine state.
PUBLIC_FORBIDDEN_KEYS = frozenset({
    "true_potential_score",
    "true_potential",
    "true_ovr",
    "dev_potential",
    "true_center_score",
    "true_shot_score",
    "base_score",
    "sanity_penalty",
    "is_transcendent",
    "transcendent_talent",
    "generational_goalie",
    "generational_cut",
    "pipeline_tier",
    "hidden_tier",
    "consensus_seed",
})


def public_entry_omits_true_potential(entry: Mapping[str, Any]) -> bool:
    """True when a public draft-board row exposes NO hidden-truth / internal field.

    A single forbidden-key check is insufficient — a whitelist-style audit rejects
    any leading-underscore scratch field and every known private-truth key.
    """
    for k in dict(entry or {}).keys():
        if isinstance(k, str) and (k.startswith("_") or k in PUBLIC_FORBIDDEN_KEYS):
            return False
    return True
