"""Franchise scouting API — draft-class prospects, assignments, and GM-driven coverage.

CANONICAL PATH for live franchise scouting overlay (scouted_percentage, assignments):
this module + franchise_sim.build_draft_class_rankings(). Legacy SimEngine prospect.py
and draft_class_generator.py are not used for live board intel.
"""

from __future__ import annotations

import hashlib
import math
import re
import uuid
from datetime import date, datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, Tuple

from services.franchise_sim import get_cached_draft_class_rankings, ensure_prospect_stats_current_for_scouting
from services.franchise_session import FranchiseSession
from services.franchise_sim import invalidate_session_payload_caches
import logging as _logging_swallow


def _int_attr(obj, name, default=-1):
    """int attribute that keeps a stored 0 (``int(getattr(o, n, -1) or -1)`` turned 0 into -1,
    so caches keyed on revision/cursor 0 never hit)."""
    v = getattr(obj, name, None)
    if v is None:
        return default
    try:
        return int(v)
    except (TypeError, ValueError):
        return default

_swallowed_log = _logging_swallow.getLogger(__name__)

DRAFT_OVR_REVEAL_THRESHOLD = 72.0
# Below this a revealed OVR is a 2-point band; only a near-complete file shows the exact number.
DRAFT_OVR_EXACT_THRESHOLD = 92.0
# Auto-managed (staff) files stop here: OVR revealed, ceiling read solid, not a full file.
AUTO_FILE_CAP = 86.0
# Staff (auto) files stop sooner further down the board: an OVR range is what a team
# needs on a third-rounder. Full staff files on everyone ran out of scout-days around
# rank 110, so later-round picks were left blank.
AUTO_FILE_CAP_MID = 78.0    # ranks 65-128
AUTO_FILE_CAP_LATE = 72.0   # ranks 129+ (the OVR-range reveal)
AUTO_ASSIGN_MAX_RANK = 224  # staff cover all seven rounds
FIRST_READ_SPEED = 1.5      # first viewings come fast; the last details are the slow part


def _auto_cap_for_rank(rank: int, key: str = "") -> float:
    """Where the staff stop on this prospect. Each file has its own stop (they used to all end on 86), and it is
    the real one: the board and his file show the same number."""
    r = int(rank or 999)
    cap = AUTO_FILE_CAP if r <= 64 else AUTO_FILE_CAP_MID if r <= 128 else AUTO_FILE_CAP_LATE
    return cap - abs(_stable_hash(str(key))) % (int(cap - AUTO_FILE_CAP_LATE) + 1) if key else cap


def _spread_staff_files(state: Dict[str, Any], entries: List[Mapping[str, Any]]) -> None:
    """Once per save: untouched staff files that all sat on the old shared stop."""
    if state.get("files_spread"):
        return
    state["files_spread"] = True
    for e in entries:
        ov = (state.get("prospects") or {}).get(str(e.get("key") or ""))
        if isinstance(ov, dict) and ov.get("auto_assigned") and not ov.get("target") and not ov.get("watchlist"):
            now, cap = float(ov.get("scouted_percentage") or 0.0), _auto_cap_for_rank(int(e.get("rank") or 999), str(e.get("key")))
            if cap < now <= 86.5:
                ov["scouted_percentage"] = cap


PUBLIC_INTEL_CLEAR_THROUGH_RANK = 45

DEFAULT_SCOUTING_BUDGET = 2_500_000

# Passive dedicated-file growth (per calendar day) — caps below locked-read threshold
# unless the GM runs explicit scouting actions.
# Was 0.42 (~170 days to the 72% reveal: longer than the scouting season). An
# average scout now reveals OVR in ~2 months; elite / region specialists faster.
PASSIVE_ASSIGNED_DAILY = 0.95
PASSIVE_WATCHLIST_DAILY = 0.16
PASSIVE_TARGET_BONUS = 0.20
PASSIVE_REGION_DAILY = 0.10
PASSIVE_TOP_RANK_DAILY = 0.0
PASSIVE_TOP_RANK_CUTOFF = 120
PASSIVE_MAX_WITHOUT_ACTION = 62.0
#: League-wide word of mouth is a rumor, not a file. It stays under the 30% tier read.
PASSIVE_BASELINE_DAILY_TOP = 0.04   # ranks 1-64
PASSIVE_BASELINE_DAILY_MID = 0.06   # ranks 65-224: league chatter reaches a tier read by spring
PASSIVE_BASELINE_DAILY_REST = 0.02
PASSIVE_BASELINE_CAP = 30.0
PASSIVE_TARGET_CAP = 78.0
PASSIVE_ASSIGN_KICKSTART = 3.0
PASSIVE_FULL_FILE_DAYS = 14
MAX_ACTIVE_DEPLOYMENTS = 4
MAX_ASSIGNED_PASSIVE_TARGETS = 64
ASSIGNMENT_FREE_SLOTS = 12
ASSIGNMENT_CAP_SLOTS_DEFAULT = 5
SPOTLIGHT_MAX_TARGETS = 5
SPOTLIGHT_PASSIVE_DAILY_BONUS = 0.85
SPOTLIGHT_MIN_RANK = 100
HIDDEN_CEILING_POOL_SIZE = 20
CEILING_FOG_DECAY_MONTH = 10
PUBLIC_OVR_DISAGREEMENT_SPAN = 5.0
FILM_STUDY_GAIN = 12.0
FILM_STUDY_HOURS = 4
DEPLOYMENT_SALARY_PER_WEEK = 48_000
DISCOVERY_REP_LATE_BLOOMER = 8
DISCOVERY_REP_EARLY_FLAMER = 5
DEPLOYMENT_DAYS = 28  # a coverage deployment runs four weeks, then ends
REGION_SPECIALIST_BONUS = 1.25
REMOTE_ACTIONS = ("film_study", "video_review", "analytics_deep_dive", "medical_review", "combine")  # no flight needed
REGION_SWEEP_BASE = 60_000.0
REGION_SWEEP_PER_PROSPECT = 400.0
REGION_SWEEP_PER_CAP = 200
DEPLOYMENT_PRICE_STEP = 0.14  # each live coverage adds this share to every scouting price
SCOUTING_LOG_MAX = 40
FILE_MILESTONES = ((100.0, "full file"), (92.0, "exact OVR"), (72.0, "OVR range"), (30.0, "tier read"))
#: One-time deep dives (a second interview / medical adds nothing).
ONE_TIME_ACTIONS = {
    "interview": "interview_status",
    "dinner": "dinner_status",
    "combine": "combine_status",
    "private_workout": "workout_status",
    "medical_review": "medical_status",
    "film_study": "film_study_complete",
}
ACTION_ALIASES = {
    "analytics": "analytics_deep_dive",
    "medical": "medical_review",
    "workout": "private_workout",
    "focus": "player_focus",
}


def _stable_hash(value):
    """Process-stable replacement for built-in hash() (salted per process via PYTHONHASHSEED)."""
    import hashlib as _hl

    return int.from_bytes(_hl.sha256(str(value).encode("utf-8")).digest()[:8], "big", signed=True)


def _draft_franchise_date_context(session: FranchiseSession) -> Dict[str, Any]:
    month: Optional[int] = None
    phase = str(getattr(session, "phase", "regular") or "regular")
    cur = int(getattr(session, "calendar_cursor", 0) or 0)
    cal = list(getattr(session, "nhl_calendar", None) or [])
    if cal and 0 <= cur < len(cal):
        cd = cal[cur]
        if isinstance(cd, dict):
            raw_month = cd.get("month")
            if raw_month is not None:
                month = int(raw_month)
            elif cd.get("iso"):
                try:
                    month = date.fromisoformat(str(cd["iso"])).month
                except Exception:
                    month = None
    if month is None:
        offseason_stage = str(getattr(session, "offseason_stage", "") or "")
        stage_month = {
            "draft_lottery": 5,
            "draft_combine": 5,
            "draft": 6,
            "re_sign": 7,
            "free_agency": 7,
            "development_report": 7,
        }
        month = stage_month.get(offseason_stage)
    return {"month": month, "phase": phase, "calendar_cursor": cur}


def _draft_period_label(month: Optional[int]) -> str:
    if month is None:
        return "Scouting season"
    if month in (8, 9, 10):
        return "Early season scouting"
    if month in (11, 12, 1):
        return "Mid-season scouting"
    if month in (2, 3, 4):
        return "Late-season scouting"
    if month == 5:
        return "Combine week"
    if month == 6:
        return "Draft week"
    if month == 7:
        return "Offseason"
    return "Scouting season"


def _draft_scout_completion(rank: int, month: Optional[int], key: str) -> float:
    base = 22.0 + max(0, 40 - min(rank, 120)) * 0.35
    month_bonus = {
        8: 0, 9: 4, 10: 8, 11: 12, 12: 16, 1: 20,
        2: 28, 3: 36, 4: 48, 5: 58, 6: 68, 7: 12,
    }.get(int(month) if month is not None else 0, 0)
    jitter = (abs(_stable_hash(str(key))) % 11) - 5
    return float(max(8.0, min(88.0, base + month_bonus + jitter)))


SKILL_KEYS = (
    "skating",
    "shooting",
    "passing",
    "defense",
    "physical",
    "hockey_iq",
    "compete",
    "poise",
    "consistency",
    "coachability",
)
_CHARACTER_SKILL_KEYS = frozenset({"compete", "poise", "consistency", "coachability"})
_PUBLIC_SKILL_FIELDS = SKILL_KEYS + (
    "skating_rating",
    "def_rating",
    "iq_rating",
    "physical_rating",
    "competitiveness",
)


def _draft_ovr_range(true_ovr: float, scouted: float, seed_key: str = "") -> Dict[str, float]:
    """Current-ability band around a known true OVR.

    Delegates to the shared band so the scouting screen, the big board and draft
    night cannot drift apart. The seed is the prospect, not the true overall.
    """
    from services.draft_ranking_logic import compute_public_ovr_band

    band = compute_public_ovr_band(
        float(true_ovr),
        float(scouted),
        seed_key=str(seed_key or "ovr"),
        reveal_threshold=float(DRAFT_OVR_REVEAL_THRESHOLD),
        exact_threshold=float(DRAFT_OVR_EXACT_THRESHOLD),
    )
    return {"low": float(band["low"]), "high": float(band["high"])}


def fog_ceiling(true_pot: float, scouted: float, seed: str) -> Tuple[float, Dict[str, float]]:
    """Scout-facing ceiling. The midpoint misses the truth until the file is exact."""
    try:
        pot = max(50.0, min(99.0, float(true_pot)))
    except (TypeError, ValueError):
        pot = 70.0
    try:
        scout = max(0.0, min(100.0, float(scouted or 0.0)))
    except (TypeError, ValueError):
        scout = 0.0
    if scout >= DRAFT_OVR_EXACT_THRESHOLD:
        shown = round(pot, 1)
        return shown, {"low": shown, "high": shown, "confidence": round(scout, 1)}
    unknown = 1.0 - scout / max(1.0, DRAFT_OVR_EXACT_THRESHOLD)
    h = abs(_stable_hash(f"{seed}:ceil"))
    bias = ((h % 21) - 10) / 10.0 * (9.0 * unknown)
    center = max(50.0, min(97.0, pot + bias))
    span = max(1.5, 12.0 * unknown)
    lo = round(max(50.0, center - span), 1)
    hi = round(min(99.0, center + span * 0.85), 1)
    if hi < lo:
        lo, hi = hi, lo
    shown = round((lo + hi) / 2.0, 1)
    return shown, {"low": lo, "high": hi, "confidence": round(scout, 1)}


def fog_skills(true_skills: Mapping[str, Any], scouted: float, seed: str) -> Tuple[Dict[str, int], Dict[str, Dict[str, int]]]:
    """Exact grades at 92%+. Wide bands from 40% (character grades from 72%)."""
    try:
        scout = max(0.0, min(100.0, float(scouted or 0.0)))
    except (TypeError, ValueError):
        scout = 0.0
    exact: Dict[str, int] = {}
    bands: Dict[str, Dict[str, int]] = {}
    if scout < 40.0 or not isinstance(true_skills, Mapping):
        return exact, bands
    for key, raw in true_skills.items():
        name = str(key)
        if name not in SKILL_KEYS:
            continue
        if name in _CHARACTER_SKILL_KEYS and scout < DRAFT_OVR_REVEAL_THRESHOLD:
            continue
        try:
            val = float(raw)
        except (TypeError, ValueError):
            continue
        if scout >= DRAFT_OVR_EXACT_THRESHOLD:
            exact[name] = int(round(max(35.0, min(99.0, val))))
            continue
        unknown = max(0.0, 1.0 - (scout - 40.0) / max(1.0, DRAFT_OVR_EXACT_THRESHOLD - 40.0))
        span = max(2.0, 12.0 * unknown)
        jitter = ((abs(_stable_hash(f"{seed}:{name}")) % 9) - 4) * 0.6 * unknown
        mid = val + jitter
        bands[name] = {
            "low": int(round(max(25.0, min(97.0, mid - span)))),
            "high": int(round(max(27.0, min(99.0, mid + span * 0.75)))),
        }
    return exact, bands


def remember_private_truth(session: FranchiseSession, prospect_id: str, row: Mapping[str, Any]) -> None:
    """Server-only true ceiling, overall, and skills. Never copied onto a public row."""
    pid = str(prospect_id or "").strip()
    if not pid or not isinstance(row, Mapping):
        return
    state = _ensure_scouting_state(session)
    bag = state.setdefault("private_truth", {})
    if not isinstance(bag, dict):
        bag = {}
        state["private_truth"] = bag
    prev = bag.get(pid) if isinstance(bag.get(pid), dict) else {}
    stored = dict(prev)
    skills = dict(stored.get("skills") or {}) if isinstance(stored.get("skills"), dict) else {}
    for key in SKILL_KEYS:
        if row.get(key) is not None:
            skills[key] = row.get(key)
    if skills:
        stored["skills"] = skills
    for src, dest in (("true_potential_score", "true_potential"), ("true_ovr", "true_ovr")):
        if row.get(src) is not None:
            try:
                stored[dest] = float(row.get(src))
            except (TypeError, ValueError):
                pass
    bag[pid] = stored


def _private_record(session: Optional[FranchiseSession], prospect_id: str) -> Dict[str, Any]:
    if session is None:
        return {}
    state = getattr(session, "scouting_state", None)
    if not isinstance(state, dict):
        return {}
    bag = state.get("private_truth")
    if not isinstance(bag, dict):
        return {}
    row = bag.get(str(prospect_id))
    return dict(row) if isinstance(row, dict) else {}


def redact_public_skills(entry: Dict[str, Any], scouted: float, seed: str) -> None:
    """Drop true skill grades from a public board row. Bands replace them."""
    true_skills = {k: entry.get(k) for k in SKILL_KEYS if entry.get(k) is not None}
    for key in _PUBLIC_SKILL_FIELDS:
        entry.pop(key, None)
    exact, bands = fog_skills(true_skills, scouted, seed)
    if exact:
        entry.update(exact)
    if bands:
        entry["skill_bands"] = bands
    else:
        entry.pop("skill_bands", None)


# --------------------------------------------------------------------------- disclosure
# One information-disclosure policy for every public draft-board row (board, stats,
# scouting screen). Thresholds are the club's OWN file (scouted_percentage):
#   <40%  no tool grades, no character grades, no floor/ceiling grades, no chapter numbers
#   40%+  tool bands (fog_skills), floor grade
#   72%+  character grades, chapter scores as a band midpoint
#   92%+  exact chapter scores and the attribute breakdown
_CHAPTER_KEYS = ("offence", "defence", "transition", "mental", "physical", "character", "overall")
_HIDDEN_ALWAYS = ("potential", "dev_potential", "true_potential", "true_potential_score", "scout_grade_true")
_CHARACTER_FIELDS = ("work_ethic", "leadership", "mental_toughness", "defensive_buy_in", "confidence",
                     "character_score", "coachability", "compete", "competitiveness", "poise", "consistency")


def redact_board_entry(entry: Dict[str, Any]) -> Dict[str, Any]:
    """Strip numbers the club hasn't earned from a public draft-board row (in place)."""
    if not isinstance(entry, dict) or entry.get("is_transcendent"):
        return entry
    try:
        pct = float(entry.get("scouted_percentage") or 0.0)
    except (TypeError, ValueError):
        pct = 0.0
    for k in _HIDDEN_ALWAYS:
        entry.pop(k, None)
    if pct < DRAFT_OVR_EXACT_THRESHOLD:
        for k in _CHAPTER_KEYS:
            entry.pop(k, None)
        # The visible ceiling grade is the fogged band's top, never the true score.
        pr = entry.get("potential_range") if isinstance(entry.get("potential_range"), Mapping) else None
        entry["ceiling_score"] = (round(float(pr.get("high")), 1) if pr and pr.get("high") is not None else None)
        cp = entry.get("chapter_profile")
        if isinstance(cp, dict):
            cp = dict(cp)
            cp.pop("breakdown", None)
            if pct < 40.0:
                cp.pop("chapters", None)
            entry["chapter_profile"] = cp
    if pct < DRAFT_OVR_REVEAL_THRESHOLD:
        for k in _CHARACTER_FIELDS:
            entry.pop(k, None)
    if pct < 40.0:
        entry["floor_score"] = None
        entry.pop("outcome_band_width", None)
        entry.pop("outcome_volatility", None)
    return entry


def _coerce_ovr_range(raw: Any) -> Optional[Dict[str, float]]:
    """Accept either {'low','high'} or a [low, high] pair from the board."""
    if isinstance(raw, Mapping):
        low, high = raw.get("low"), raw.get("high")
    elif isinstance(raw, (list, tuple)) and len(raw) == 2:
        low, high = raw[0], raw[1]
    else:
        return None
    if low is None or high is None:
        return None
    try:
        return {"low": round(float(low), 1), "high": round(float(high), 1)}
    except (TypeError, ValueError):
        return None

ACTION_SCOUTED_GAIN: Dict[str, float] = {
    "region_sweep": 6.0,
    "player_focus": 10.0,
    "live_viewing": 14.0,
    "video_review": 5.0,
    "character_check": 8.0,
    "analytics_deep_dive": 9.0,
    "interview": 7.0,
    "dinner": 11.0,
    "combine": 12.0,
    "private_workout": 15.0,
    "medical_review": 10.0,
    "film_study": FILM_STUDY_GAIN,
    # Bulk trips (see SCOUTING_TRIPS): small gains across many files.
    "board_tour": 3.0,
    "showcase_circuit": 5.0,
    "league_tour": 6.0,
    "draft_range_trip": 8.0,
    "position_sweep": 4.0,
    "sleeper_hunt": 7.0,
}

#: Up-front bulk scouting trips. Flat crew cost + a little per file (capped), and a
#: cap on how far a trip alone can push a file, so scouts and deep dives still matter.
SCOUTING_TRIPS: Dict[str, Dict[str, Any]] = {
    "board_tour": {
        "label": "Board-wide tour",
        "blurb": "Your whole staff hits the road. Every prospect on the board gets a look.",
        "base": 140_000.0, "per": 80.0, "per_cap": 1000, "file_cap": 40.0,
    },
    "showcase_circuit": {
        "label": "Showcase circuit",
        "blurb": "Top Prospects Game, Hlinka Gretzky and U18s: the top 96 on the board.",
        "base": 90_000.0, "per": 350.0, "per_cap": 96, "file_cap": 62.0, "top_n": 96,
    },
    "league_tour": {
        "label": "League tour",
        "blurb": "Two weeks in one league. Every draft-eligible player in it.",
        "base": 55_000.0, "per": 300.0, "per_cap": 200, "file_cap": 62.0,
    },
    "draft_range_trip": {
        "label": "Draft-range trip",
        "blurb": "Cross-check the players you can actually pick at your two slots.",
        "base": 45_000.0, "per": 1_100.0, "per_cap": 64, "file_cap": 78.0,
    },
    "position_sweep": {
        "label": "Position sweep",
        "blurb": "One position, every league. Good for filling a hole in the pipeline.",
        "base": 60_000.0, "per": 220.0, "per_cap": 330, "file_cap": 55.0,
    },
    "sleeper_hunt": {
        "label": "Sleeper hunt",
        "blurb": "Ranked 100+ and barely scouted: dig for the late-round steal.",
        "base": 65_000.0, "per": 180.0, "per_cap": 400, "file_cap": 45.0,
        "min_rank": 100, "max_scouted": 25.0,
    },
}

INTENSITY_MULT = {
    "light": 0.72,
    "normal": 1.0,
    "heavy": 1.32,
    "all_in": 1.65,
}

POST_ROUTE_ACTION = {
    "assign": "assign",
    "reassign": "reassign",
    "cancel": "cancel",
    "interview": "interview",
    "dinner": "dinner",
    "combine": "combine",
    "private-workout": "private_workout",
    "private_workout": "private_workout",
    "request-medical": "medical_review",
    "medical_review": "medical_review",
    "focus": "player_focus",
    "film-study": "film_study",
    "film_study": "film_study",
}


def _slug(value: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", str(value or "").strip().lower())
    return s.strip("-") or "unknown"


def _ledger_view(session: Any, state: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Recent budget movements, newest first. Deposits you can't explain are worth a look."""
    cal = getattr(session, "nhl_calendar", None) or []
    out = []
    for row in reversed(list(state.get("budget_ledger") or [])[-12:]):
        d = int(row.get("day") or 0)
        iso = str(cal[d].get("iso") or "") if 0 <= d < len(cal) and isinstance(cal[d], dict) else ""
        out.append({"date": iso, "label": str(row.get("label") or ""), "amount": int(row.get("amount") or 0)})
    return out


def _ensure_scouting_state(session: FranchiseSession) -> Dict[str, Any]:
    raw = getattr(session, "scouting_state", None)
    if not isinstance(raw, dict):
        raw = {}
        session.scouting_state = raw
    raw.setdefault("budget", DEFAULT_SCOUTING_BUDGET)
    raw.setdefault("used_budget", 0.0)
    raw.setdefault("prospects", {})
    raw.setdefault("assignments", [])
    raw.setdefault("watchlist", [])
    raw.setdefault("active_deployments", [])
    raw.setdefault("scout_posts", {})
    raw.setdefault("scout_spotlight", [])
    raw.setdefault("scout_reputation", 50.0)
    raw.setdefault("hidden_ceiling_pool", [])
    raw.setdefault("public_miss_markers", {})
    raw.setdefault("assignment_cap_slots", ASSIGNMENT_CAP_SLOTS_DEFAULT)
    raw.setdefault("discoveries", [])
    # Staff-managed scouting is on by default; hardcore players can switch it off.
    raw.setdefault("auto_manage", True)
    return raw


def _class_signature(entries: List[Mapping[str, Any]]) -> str:
    """Stable id for the current draft class (top of the board), so scouting can tell
    when the class turns over at the draft."""
    keys = sorted(str(e.get("key") or e.get("id") or "") for e in (entries or [])[:60])
    if not keys:
        return ""
    return hashlib.md5("|".join(keys).encode("utf-8")).hexdigest()[:12]


def _sync_scouting_class(session: FranchiseSession, state: Dict[str, Any], entries: List[Mapping[str, Any]]) -> bool:
    """New draft class → new scouting year.

    Drops files on players who are no longer in the class (drafted / aged out) so
    their assigned scouts, Spotlight and watchlist slots free up, clears coverage
    deployments, and resets the season's spend. (None of this ever reset before:
    after the first draft the budget stayed spent and slots stayed full.)"""
    sig = _class_signature(entries)
    if not sig:
        return False
    prev = str(state.get("class_signature") or "")
    if prev == sig:
        return False
    live = {str(e.get("key") or e.get("id") or "") for e in entries}
    first_sync = not prev
    prospects = state.get("prospects") if isinstance(state.get("prospects"), dict) else {}
    state["prospects"] = {k: v for k, v in prospects.items() if k in live}
    truth = state.get("private_truth")
    if isinstance(truth, dict):
        state["private_truth"] = {k: v for k, v in truth.items() if k in live}
    state["watchlist"] = [x for x in list(state.get("watchlist") or []) if str(x) in live]
    state["scout_spotlight"] = [x for x in _spotlight_ids(state) if x in live]
    if not first_sync:
        state["used_budget"] = 0.0
        state["active_deployments"] = []
        state["scout_posts"] = {}
        state["assignments"] = []
        state["deployment_salary_week"] = -1
        state["season_spend_reset_at"] = int(getattr(session, "calendar_cursor", 0) or 0)
    state["class_signature"] = sig
    session._cached_scouting_prospects_payload = None
    session._cached_scouting_world_payload = None
    return True


def _scout_lookup(session: FranchiseSession, assigned: str) -> Optional[Dict[str, Any]]:
    """Assigned scout by id or name (Draft Class stores the name, Scouting the id)."""
    a = str(assigned or "").strip().lower()
    if not a:
        return None
    for sc in _scout_pool(session):
        if a in (str(sc.get("id") or "").lower(), str(sc.get("name") or "").lower()):
            return sc
    return None


def _scout_speed_mult(session: FranchiseSession, assigned: str, entry: Mapping[str, Any]) -> float:
    """Better scouts build files faster; a scout in his own region (or the goalie
    scout on a goalie) gets a specialist bonus."""
    sc = _scout_lookup(session, assigned)
    if sc is None:
        return 1.0
    mult = float(sc.get("speed_mult") or 1.0)
    pos = str(entry.get("position") or "").upper()
    region = str(entry.get("region") or "") or _region_for_country(str(entry.get("country") or ""))
    spec = str(sc.get("region") or "")
    if (spec == "Goaltending" and pos == "G") or (spec and spec == region and pos != "G"):
        mult *= REGION_SPECIALIST_BONUS
    from services.war_room import speed as war_speed

    mult *= war_speed(session, sc.get("id"))
    pers = SCOUT_PERSONALITIES.get(_scout_personality(session, sc), {})
    if pers.get("producer_speed"):
        try:
            if float(entry.get("nhle") or 0) >= 22.0:
                mult *= float(pers["producer_speed"])
        except (TypeError, ValueError):
            pass
    if pers.get("sleeper_speed") and int(entry.get("rank") or 0) > 64:
        mult *= float(pers["sleeper_speed"])
    return mult


def _expire_deployments(state: Dict[str, Any], cur_cursor: int) -> bool:
    deployments = list(state.get("active_deployments") or [])
    keep = [d for d in deployments if cur_cursor - int(d.get("since_cursor") or 0) < DEPLOYMENT_DAYS]
    if len(keep) != len(deployments):
        state["active_deployments"] = keep
        return True
    return False


def _assignment_slot_limit(state: Mapping[str, Any]) -> int:
    slots = int(state.get("assignment_cap_slots") or ASSIGNMENT_CAP_SLOTS_DEFAULT)
    return min(MAX_ASSIGNED_PASSIVE_TARGETS, ASSIGNMENT_FREE_SLOTS + max(0, slots) * 10)


def _assigned_within_cap(state: Mapping[str, Any]) -> set:
    """The oldest assignments that still fit the slot limit. Extras get no assigned rate."""
    limit = _assignment_slot_limit(state)
    prospects = state.get("prospects") if isinstance(state.get("prospects"), dict) else {}
    rows: List[Tuple[int, str]] = []
    for key, ov in prospects.items():
        if not isinstance(ov, dict) or not str(ov.get("assigned_scout") or "").strip():
            continue
        try:
            at = int(ov.get("assigned_at_cursor")) if ov.get("assigned_at_cursor") is not None else 10**9
        except (TypeError, ValueError):
            at = 10**9
        rows.append((at, str(key)))
    rows.sort()
    return {pid for _, pid in rows[:limit]}


def _count_assigned_prospects(state: Mapping[str, Any]) -> int:
    prospects = state.get("prospects") if isinstance(state.get("prospects"), dict) else {}
    return sum(
        1
        for ov in prospects.values()
        if isinstance(ov, dict) and str(ov.get("assigned_scout") or "").strip()
    )


def _spotlight_ids(state: Mapping[str, Any]) -> List[str]:
    return [str(x) for x in (state.get("scout_spotlight") or []) if str(x).strip()]


def get_hidden_ceiling_pool(session: FranchiseSession) -> set:
    state = _ensure_scouting_state(session)
    return {str(x) for x in (state.get("hidden_ceiling_pool") or []) if str(x).strip()}


def ensure_scouting_markers(session: FranchiseSession, entries: List[Mapping[str, Any]]) -> None:
    """Seed hidden-ceiling sleepers (~20) and public-miss tags for the draft class."""
    state = _ensure_scouting_state(session)
    # Keyed to the draft class itself (it changes at the draft, not at season rollover).
    sy = _class_signature(entries)
    if state.get("markers_season") == sy and state.get("hidden_ceiling_pool"):
        return

    pool_candidates: List[Tuple[float, int, str]] = []
    misses: Dict[str, str] = {}
    for e in entries:
        key = str(e.get("key") or e.get("id") or "")
        if not key:
            continue
        rank = int(e.get("rank") or 999)
        true_pot = float(e.get("true_potential_score") or e.get("potential_score") or 0)
        consensus = float(e.get("consensus_potential_score") or true_pot * 0.82)
        gap = true_pot - consensus
        bust = bool(e.get("is_bust_risk") or e.get("character_concerns"))

        if rank >= PUBLIC_INTEL_CLEAR_THROUGH_RANK + 1 and (
            gap >= 5.0 or (_scouting_rng(session, key, "hid") > 0.9 and gap >= 2.5)
        ):
            pool_candidates.append((gap, rank, key))

        if rank >= 130 and gap >= 7.0 and true_pot >= 78.0:
            misses[key] = "late_bloomer"
        elif 12 <= rank <= 38 and (bust or gap <= -5.0):
            misses[key] = "early_flamer"

    pool_candidates.sort(key=lambda x: (-x[0], x[1]))
    state["hidden_ceiling_pool"] = [k for _, _, k in pool_candidates[:HIDDEN_CEILING_POOL_SIZE]]
    state["public_miss_markers"] = misses
    state["markers_season"] = sy

    for key, mtype in misses.items():
        ov = _prospect_overlay(state, key)
        if not ov.get("public_miss_type"):
            _set_prospect_overlay(state, key, {"public_miss_type": mtype})


def _film_study_eligible(state: Mapping[str, Any], prospect_id: str) -> bool:
    watchlist = {str(x) for x in (state.get("watchlist") or [])}
    overlay = _prospect_overlay(state, prospect_id)
    if bool(overlay.get("watchlist")) or prospect_id in watchlist:
        return True
    return bool(str(overlay.get("assigned_scout") or "").strip())


def _apply_film_study_reveals(
    entry: Mapping[str, Any],
    patch: Dict[str, Any],
    *,
    session: Optional[FranchiseSession] = None,
    prospect_id: str = "",
) -> None:
    """Reveal off-sheet traits from tape — decision-making, maturity, system fit."""
    reveals: List[str] = []
    priv = _private_record(session, prospect_id)
    skills = priv.get("skills") if isinstance(priv.get("skills"), dict) else {}
    iq = skills.get("hockey_iq") if isinstance(skills, dict) else None
    if iq is None:
        iq = entry.get("iq_rating") or entry.get("hockey_iq")
    coach = skills.get("coachability") if isinstance(skills, dict) else None
    if coach is None:
        coach = entry.get("coachability")
    compete = skills.get("compete") if isinstance(skills, dict) else None
    if compete is None:
        compete = entry.get("compete") or entry.get("competitiveness")
    # Exact numbers used to print here. The graded, scout-read version now lives
    # in the file's evidence (see _add_evidence); tape only names the role.
    del iq, coach, compete
    role = str(entry.get("player_type") or entry.get("projection") or "").strip()
    if role:
        reveals.append(f"System fit: {role}")
    patch["film_study_complete"] = True
    patch["film_study_hours"] = FILM_STUDY_HOURS
    traits = list(patch.get("traits") or [])
    for line in reveals:
        if line not in traits:
            traits.append(line)
    patch["traits"] = traits[-10:]
    notes = list(patch.get("notes") or [])
    notes.append(f"Film study ({FILM_STUDY_HOURS}h) — off-ice traits unlocked.")
    patch["notes"] = notes[-12:]


def _maybe_award_discovery(
    session: FranchiseSession,
    state: Dict[str, Any],
    prospect_id: str,
    overlay: Mapping[str, Any],
    entry: Mapping[str, Any],
    new_pct: float,
) -> None:
    if new_pct < DRAFT_OVR_REVEAL_THRESHOLD:
        return
    if overlay.get("miss_discovered"):
        return
    mtype = str(overlay.get("public_miss_type") or (state.get("public_miss_markers") or {}).get(prospect_id) or "")
    if not mtype:
        return
    rep = float(state.get("scout_reputation") or 50.0)
    bonus = DISCOVERY_REP_LATE_BLOOMER if mtype == "late_bloomer" else DISCOVERY_REP_EARLY_FLAMER
    state["scout_reputation"] = round(min(99.0, rep + bonus), 1)
    discoveries = list(state.get("discoveries") or [])
    discoveries.append(
        {
            "prospect_id": prospect_id,
            "name": str(entry.get("name") or ""),
            "type": mtype,
            "rep_bonus": bonus,
            "rank": int(entry.get("rank") or 0),
        }
    )
    state["discoveries"] = discoveries[-24:]
    _set_prospect_overlay(state, prospect_id, {"miss_discovered": True})


def _milestone_for(before: float, after: float) -> str:
    for threshold, label in FILE_MILESTONES:
        if before < threshold <= after:
            return label
    return ""


def _log_scouting(session: FranchiseSession, state: Dict[str, Any], kind: str, text: str, **extra: Any) -> None:
    """Short history of what scouting did, for the Ops "what did I get" feed."""
    cur = int(getattr(session, "calendar_cursor", 0) or 0)
    row = {"kind": kind, "text": text, "cursor": cur}
    try:
        row["date"] = _calendar_iso(session, cur)
    except Exception:
        row["date"] = ""
    row.update({k: v for k, v in extra.items() if v is not None})
    log = list(state.get("log") or [])
    log.append(row)
    state["log"] = log[-SCOUTING_LOG_MAX:]


def _deployment_cost_multiplier(state: Mapping[str, Any]) -> float:
    n = len(list(state.get("active_deployments") or []))
    return 1.0 + max(0, n) * DEPLOYMENT_PRICE_STEP


def _charge_deployment_salary(
    session: FranchiseSession,
    state: Dict[str, Any],
    *,
    cur_cursor: int,
) -> bool:
    deployments = list(state.get("active_deployments") or [])
    if not deployments:
        return False
    week_bucket = int(cur_cursor) // 7
    last_bucket = int(state.get("deployment_salary_week") or -1)
    if week_bucket <= last_bucket:
        return False
    weekly = len(deployments) * DEPLOYMENT_SALARY_PER_WEEK
    budget = float(state.get("budget") or DEFAULT_SCOUTING_BUDGET)
    used = float(state.get("used_budget") or 0.0)
    if used + weekly > budget:
        # Out of money: the scouts come home instead of running the budget negative.
        state["active_deployments"] = []
        state["deployment_salary_week"] = week_bucket
        state["deployments_recalled"] = True
        return True
    state["used_budget"] = used + float(weekly)
    state["deployment_salary_week"] = week_bucket
    state["deployment_salary_last"] = weekly
    return True


def _register_coverage_deployment(
    state: Dict[str, Any],
    session: FranchiseSession,
    *,
    kind: str,
    deploy_id: str,
) -> None:
    """Track an active regional/country deployment for passive daily coverage."""
    slug = _slug(deploy_id)
    if not slug or slug == "unknown":
        return
    deployments: List[Dict[str, Any]] = [
        d for d in list(state.get("active_deployments") or [])
        if not (str(d.get("kind") or "") == kind and _slug(str(d.get("id") or "")) == slug)
    ]
    deployments.append({
        "kind": kind,
        "id": deploy_id,
        "since_cursor": int(getattr(session, "calendar_cursor", 0) or 0),
    })
    state["active_deployments"] = deployments[-MAX_ACTIVE_DEPLOYMENTS:]


def _weeks_until_draft_for(session: Any, month: Optional[int]) -> Optional[float]:
    """Weeks to the draft from the same calendar date and draft marker the header
    countdown uses, so Scouting HQ can never say "9 weeks" while the header says
    "1 day" (the month-only estimate read a stale regular-season cursor in the
    offseason). Falls back to the month estimate if the calendar isn't available."""
    try:
        from services.franchise_sim import _event_days_payload, _entry_draft_is_live, _scouting_calendar_iso

        if _entry_draft_is_live(session):
            return 0.0
        now_iso = _scouting_calendar_iso(session)
        season_year = int(getattr(session, "season_calendar_year", 0) or 0)
        if now_iso and season_year:
            row = _event_days_payload("draft", "Draft", now_iso, season_year)
            days = row.get("days_until")
            if days is not None:
                return round(max(0.0, float(days)) / 7.0, 1)
    except Exception:
        pass
    return _weeks_until_draft(month)


def _weeks_until_draft(month: Optional[int]) -> Optional[float]:
    if month is None:
        return None
    if month == 6:
        return 0.0
    if month < 6:
        return round((6 - month) * 4.3, 1)
    return round((12 - month + 6) * 4.3, 1)


def _passive_cap_for_overlay(
    overlay: Mapping[str, Any],
    *,
    assigned: bool,
    is_target: bool,
    cur_cursor: int,
) -> float:
    """Cap for dedicated-file passive growth; assigned scouts unlock 100% after 14 days."""
    if assigned:
        assigned_at = overlay.get("assigned_at_cursor")
        if assigned_at is not None:
            try:
                if max(0, cur_cursor - int(assigned_at)) >= PASSIVE_FULL_FILE_DAYS:
                    return 100.0
            except (TypeError, ValueError):
                pass
        return PASSIVE_TARGET_CAP
    if is_target:
        return PASSIVE_TARGET_CAP
    return PASSIVE_MAX_WITHOUT_ACTION


def _passive_daily_rate(
    entry: Mapping[str, Any],
    overlay: Mapping[str, Any],
    *,
    assigned: bool,
    on_watchlist: bool,
    is_target: bool,
    in_deployed_region: bool,
    assigned_under_cap: bool,
) -> float:
    rate = 0.0
    if assigned and assigned_under_cap:
        rate += PASSIVE_ASSIGNED_DAILY
    if on_watchlist:
        rate += PASSIVE_WATCHLIST_DAILY
    if is_target:
        rate += PASSIVE_TARGET_BONUS
    if in_deployed_region:
        rate += PASSIVE_REGION_DAILY
    rank = int(entry.get("rank") or 999)
    try:
        current = float(overlay.get("scouted_percentage") or 0.0)
    except (TypeError, ValueError):
        current = 0.0
    if current <= 0.0 and rank <= PASSIVE_TOP_RANK_CUTOFF:
        rate += PASSIVE_TOP_RANK_DAILY
    return rate


def _scout_file_timeline(
    session: FranchiseSession,
    entry: Mapping[str, Any],
    overlay: Mapping[str, Any],
    state: Mapping[str, Any],
) -> Dict[str, Any]:
    """Project days to OVR reveal (72%) and full file (100%) from passive growth."""
    ctx = _draft_franchise_date_context(session)
    month = ctx.get("month")
    cur_cursor = int(getattr(session, "calendar_cursor", 0) or 0)
    try:
        current = float(overlay.get("scouted_percentage") or 0.0)
    except (TypeError, ValueError):
        current = 0.0

    assigned = bool(str(overlay.get("assigned_scout") or "").strip())
    watchlist = {str(x) for x in (state.get("watchlist") or [])}
    pid = str(entry.get("key") or entry.get("id") or "")
    on_watchlist = bool(overlay.get("watchlist")) or pid in watchlist
    is_target = bool(overlay.get("target"))
    deployments = list(state.get("active_deployments") or [])
    deployed_regions = {
        _slug(str(d.get("id") or ""))
        for d in deployments
        if str(d.get("kind") or "") == "region"
    }
    deployed_countries = {
        _slug(str(d.get("id") or ""))
        for d in deployments
        if str(d.get("kind") or "") == "country"
    }
    country_slug = _slug(str(entry.get("country") or ""))
    region_slug = _slug(str(entry.get("region") or ""))
    if not region_slug:
        region_slug = _slug(_region_for_country(str(entry.get("country") or "")))
    in_deployed = country_slug in deployed_countries or region_slug in deployed_regions

    pid_key = str(entry.get("key") or entry.get("id") or "")
    assigned_under_cap = pid_key in _assigned_within_cap(state)
    spotlight = set(_spotlight_ids(state))

    daily = _passive_daily_rate(
        entry,
        overlay,
        assigned=assigned,
        on_watchlist=on_watchlist,
        is_target=is_target,
        in_deployed_region=in_deployed,
        assigned_under_cap=assigned_under_cap,
    )
    if assigned and assigned_under_cap:
        daily += PASSIVE_ASSIGNED_DAILY * (
            _scout_speed_mult(session, str(overlay.get("assigned_scout") or ""), entry) - 1.0
        )
    if pid_key in spotlight and assigned and assigned_under_cap:
        daily += SPOTLIGHT_PASSIVE_DAILY_BONUS
    if month == 7:
        daily *= 0.35

    cap = _passive_cap_for_overlay(
        overlay, assigned=assigned, is_target=is_target, cur_cursor=cur_cursor
    )
    # Inside the 14-day window an assigned file is capped now but will reach 100%:
    # project against the unlocked cap instead of reporting "never".
    if assigned and cap < 100.0:
        cap = 100.0
    weeks_draft = _weeks_until_draft_for(session, month)

    def _days_to(target: float) -> Optional[int]:
        if daily <= 0.0 or current >= min(target, cap):
            return 0 if current >= target else None
        need = min(target, cap) - current
        if need <= 0:
            return 0
        return int(math.ceil(need / daily))

    days_72 = _days_to(DRAFT_OVR_REVEAL_THRESHOLD)
    days_100 = _days_to(100.0) if cap >= 100.0 else None
    days_full_cap = _days_to(cap) if cap < 100.0 else days_100

    assigned_at = overlay.get("assigned_at_cursor")
    days_until_full_unlock = None
    if assigned and assigned_at is not None:
        try:
            days_until_full_unlock = max(0, PASSIVE_FULL_FILE_DAYS - (cur_cursor - int(assigned_at)))
        except (TypeError, ValueError):
            days_until_full_unlock = PASSIVE_FULL_FILE_DAYS

    return {
        "dedicated_pct": round(current, 1),
        "passive_daily_pct": round(daily, 2),
        "passive_cap_pct": round(cap, 1),
        "days_to_ovr_reveal": days_72,
        "days_to_full_file": days_100,
        "days_to_passive_cap": days_full_cap,
        "weeks_until_draft": weeks_draft,
        "ovr_reveal_before_draft": (
            days_72 is not None and weeks_draft is not None and days_72 <= weeks_draft * 7
        ) if days_72 is not None and weeks_draft is not None else None,
        "full_file_before_draft": (
            days_100 is not None and weeks_draft is not None and days_100 <= weeks_draft * 7
        ) if days_100 is not None and weeks_draft is not None else None,
        "days_until_passive_full_unlock": days_until_full_unlock,
        "passive_cap_tooltip": (
            "Passive files cap at 62% without an assigned scout. "
            "Assign a scout — after 14 days on file, passive growth can reach 100%. "
            "Deep-dive actions (interview, medical) still accelerate locked reads."
        ),
    }


def _scouting_intel_rules() -> Dict[str, Any]:
    return {
        "public_ceiling_clear_through_rank": PUBLIC_INTEL_CLEAR_THROUGH_RANK,
        "public_ceiling_label": (
            f"Public ceiling intel is clear through pick ~{PUBLIC_INTEL_CLEAR_THROUGH_RANK}. "
            "Later picks need your dedicated file (YOU column) to reopen ceiling fog."
        ),
        "passive_cap_without_assign": PASSIVE_MAX_WITHOUT_ACTION,
        "passive_cap_assigned": PASSIVE_TARGET_CAP,
        "passive_full_file_days": PASSIVE_FULL_FILE_DAYS,
        "passive_cap_tooltip": (
            "Passive files cap at 62% without an assigned scout. "
            "Assign a scout — after 14 days on file, passive growth can reach 100%. "
            "Deep-dive actions (interview, medical) still accelerate locked reads."
        ),
        "ovr_reveal_threshold": DRAFT_OVR_REVEAL_THRESHOLD,
        "max_active_deployments": MAX_ACTIVE_DEPLOYMENTS,
        "region_sweep_gain_pct": ACTION_SCOUTED_GAIN["region_sweep"],
        "region_passive_daily_pct": PASSIVE_REGION_DAILY,
        "spotlight_max_targets": SPOTLIGHT_MAX_TARGETS,
        "spotlight_daily_bonus_pct": SPOTLIGHT_PASSIVE_DAILY_BONUS,
        "hidden_ceiling_pool_size": HIDDEN_CEILING_POOL_SIZE,
        "ceiling_fog_decay_month": CEILING_FOG_DECAY_MONTH,
        "public_ovr_disagreement_span": PUBLIC_OVR_DISAGREEMENT_SPAN,
        "film_study_hours": FILM_STUDY_HOURS,
        "deployment_salary_per_week": DEPLOYMENT_SALARY_PER_WEEK,
        "assignment_free_slots": ASSIGNMENT_FREE_SLOTS,
        "assignment_cap_slots_default": ASSIGNMENT_CAP_SLOTS_DEFAULT,
    }


def apply_passive_scouting_progress(session: FranchiseSession, *, days: int = 1) -> bool:
    """Apply passive dedicated-file growth for assigned/shortlist/deployed targets."""
    step_days = max(1, int(days or 1))
    state = _ensure_scouting_state(session)
    ctx = _draft_franchise_date_context(session)
    month = ctx.get("month")
    offseason_gain_mult = 0.35 if month == 7 else 1.0

    entries = _draft_entries(session, background=True)
    if not entries:
        return False
    class_changed = _sync_scouting_class(session, state, entries)
    ensure_scouting_markers(session, entries)
    cur_cursor = int(getattr(session, "calendar_cursor", 0) or 0)
    expired = _expire_deployments(state, cur_cursor)
    if state.get("auto_manage"):
        week = cur_cursor // 3  # rotate finished files out every few days, not weekly
        if int(state.get("auto_manage_week") if state.get("auto_manage_week") is not None else -1) != week:
            state["auto_manage_week"] = week
            try:
                auto_assign_scouts(session, entries=entries)
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)

    watchlist = {str(x) for x in (state.get("watchlist") or [])}
    spotlight = set(_spotlight_ids(state))
    deployments = list(state.get("active_deployments") or [])
    deployed_regions = {
        _slug(str(d.get("id") or ""))
        for d in deployments
        if str(d.get("kind") or "") == "region"
    }
    deployed_countries = {
        _slug(str(d.get("id") or ""))
        for d in deployments
        if str(d.get("kind") or "") == "country"
    }

    _spread_staff_files(state, entries)
    allowed_assigned = _assigned_within_cap(state)
    try:
        obj_targets = _objective_targets(session, state, entries)
    except Exception:
        obj_targets = {}
        _swallowed_log.debug("suppressed exception", exc_info=True)

    changed = _charge_deployment_salary(session, state, cur_cursor=cur_cursor) or class_changed or expired
    changed = _charge_scout_posts(session, state, cur_cursor) or changed
    sync_desk_budget(session)
    area_mult: Dict[str, float] = {}
    for _sid, _post in _scout_posts(state).items():
        _psc = _scout_lookup(session, _sid)
        if _psc is not None:
            area_mult[_post["place"]] = max(area_mult.get(_post["place"], 0.0), _post_mult(_psc, _post["place"]))
    director_speed = _dept_speed(session)
    milestones: List[Dict[str, Any]] = []
    disc_before = len(list(state.get("discoveries") or []))
    for entry in entries:
        pid = str(entry.get("key") or entry.get("id") or "")
        if not pid:
            continue
        overlay = _prospect_overlay(state, pid)
        try:
            current = float(overlay.get("scouted_percentage") or 0.0)
        except (TypeError, ValueError):
            current = 0.0
        if current >= 100.0:
            continue

        gain = 0.0
        assigned = str(overlay.get("assigned_scout") or "").strip()
        on_watchlist = bool(overlay.get("watchlist")) or pid in watchlist
        is_target = bool(overlay.get("target"))

        if assigned and pid in allowed_assigned:
            _site = 1.0 if not area_mult else POST_HERE_MULT if place_for(entry) in area_mult else POST_AWAY_MULT
            gain += PASSIVE_ASSIGNED_DAILY * _scout_speed_mult(session, assigned, entry) * _site
        if pid in spotlight and assigned and pid in allowed_assigned:
            gain += SPOTLIGHT_PASSIVE_DAILY_BONUS
        if on_watchlist:
            gain += PASSIVE_WATCHLIST_DAILY
        if is_target:
            gain += PASSIVE_TARGET_BONUS
        obj_scout = obj_targets.get(pid)
        if obj_scout is not None:
            if obj_scout.get("_post_mult"):
                gain += POST_DAILY * float(obj_scout["_post_mult"])
            else:
                gain += OBJECTIVE_DAILY * _scout_speed_mult(session, str(obj_scout.get("id") or ""), entry)
        elif area_mult and place_for(entry) in area_mult:
            gain += POST_AREA_DAILY * area_mult[place_for(entry)]

        country_slug = _slug(str(entry.get("country") or ""))
        region_slug = _slug(str(entry.get("region") or ""))
        if not region_slug:
            region_slug = _slug(_region_for_country(str(entry.get("country") or "")))
        if country_slug in deployed_countries or region_slug in deployed_regions:
            gain += PASSIVE_REGION_DAILY

        rank = int(entry.get("rank") or 999)
        if current <= 0.0 and rank <= PASSIVE_TOP_RANK_CUTOFF:
            gain += PASSIVE_TOP_RANK_DAILY

        # Nobody working the file: league chatter still moves it a little, to a tier read.
        baseline_only = gain <= 0.0
        if baseline_only:
            if current >= PASSIVE_BASELINE_CAP:
                continue
            if rank <= 64:
                gain = PASSIVE_BASELINE_DAILY_TOP
            elif rank <= AUTO_ASSIGN_MAX_RANK:
                gain = PASSIVE_BASELINE_DAILY_MID
            else:
                gain = PASSIVE_BASELINE_DAILY_REST

        if assigned and current < DRAFT_OVR_REVEAL_THRESHOLD:
            gain *= FIRST_READ_SPEED
        gain *= float(step_days) * offseason_gain_mult
        gain *= director_speed  # scouting director (league_operations staff)

        cap = _passive_cap_for_overlay(
            overlay,
            assigned=bool(assigned),
            is_target=is_target,
            cur_cursor=int(getattr(session, "calendar_cursor", 0) or 0),
        )

        if overlay.get("auto_assigned") and not is_target and not on_watchlist:
            # Staff-run files reveal OVR + a solid ceiling read; a hand-run file goes deeper.
            cap = min(cap, _auto_cap_for_rank(rank, pid))
        if baseline_only:
            cap = min(cap, PASSIVE_BASELINE_CAP)
        obj_cap, obj_mark = (OBJECTIVE_FILE_CAP, DRAFT_OVR_REVEAL_THRESHOLD)
        if obj_scout is not None:
            _okey = str(((state.get("scout_objectives") or {}).get(str(obj_scout.get("id") or "")) or {}).get("key") or "")
            obj_cap, obj_mark = (100.0, DRAFT_OVR_REVEAL_THRESHOLD) if obj_scout.get("_post_mult") else _objective_cap(_okey)
            cap = max(cap, obj_cap)
        new_pct = min(cap, current + gain)
        if new_pct <= current + 0.005:
            continue
        if obj_scout is not None and current < obj_mark <= new_pct:
            try:
                _set_prospect_overlay(state, pid, {"evidence_scout": str(obj_scout.get("id") or "")})
                _file_objective_report(session, state, obj_scout, entry, pid, entries)
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)

        _set_prospect_overlay(state, pid, {"scouted_percentage": round(new_pct, 1)})
        _maybe_award_discovery(session, state, pid, overlay, entry, new_pct)
        unlock = _milestone_for(current, new_pct)
        if unlock and unlock != "tier read":
            milestones.append({"id": pid, "name": str(entry.get("name") or ""), "rank": int(entry.get("rank") or 0), "unlock": unlock, "after": round(new_pct, 1)})
        changed = True

    if milestones:
        milestones.sort(key=lambda m: m.get("rank") or 999)
        parts = []
        # Reads like a scouting report, not a field-unlock log.
        _phrase = {
            "OVR range": "First full evaluations in on",
            "exact OVR": "Second viewings confirm the read on",
            "full file": "Final dossiers delivered for",
        }
        for _thr, label in FILE_MILESTONES:
            grp = [m["name"] for m in milestones if m["unlock"] == label]
            if grp:
                lead = _phrase.get(label, f"{label}:")
                parts.append(f"{lead} " + ", ".join(grp[:3]) + (f" and {len(grp) - 3} more" if len(grp) > 3 else ""))
        _log_scouting(
            session, state, "milestone",
            " · ".join(parts),
            gains=milestones[:8], count=len(milestones),
        )
    for d in list(state.get("discoveries") or [])[disc_before:]:
        kind = "a late bloomer" if d.get("type") == "late_bloomer" else "an early flamer"
        _log_scouting(
            session, state, "discovery",
            f"Discovery: {d.get('name')} (#{d.get('rank')}) is {kind} the public board has wrong · +{d.get('rep_bonus')} scout reputation",
            prospect_id=d.get("prospect_id"),
        )
    if changed:
        session._cached_scouting_prospects_payload = None
        session._cached_scouting_world_payload = None
    return changed


def _region_for_country(country: str) -> str:
    cl = str(country or "").strip().lower()
    if cl in ("canada", "united states", "usa", "us"):
        return "North America"
    if cl in ("sweden", "finland", "norway", "denmark"):
        return "Scandinavia"
    if cl in ("russia", "belarus", "kazakhstan"):
        return "Russia / CIS"
    if cl and cl not in ("unknown", ""):
        return "Europe"
    return "International"


def _scouting_phase(session: FranchiseSession) -> str:
    ctx = _draft_franchise_date_context(session)
    month = ctx.get("month")
    if month is None or month in (8, 9, 10):
        return "early"
    if month == 11:
        return "mid"
    if month in (12, 1):
        return "mid"
    if month in (2, 3, 4):
        return "late"
    if month == 5:
        return "combine"
    if month == 6:
        return "draft_week"
    if month == 7:
        return "offseason"
    return "early"


def _season_label(session: FranchiseSession) -> str:
    y = int(getattr(session, "season_calendar_year", 2025) or 2025)
    return f"{y}–{y + 1}"


def _intensity_mult(intensity: str) -> float:
    return float(INTENSITY_MULT.get(str(intensity or "normal").lower(), 1.0))


def sync_desk_budget(session: FranchiseSession) -> float:
    """Desk dollars follow club revenue and the league scouting-budget rule."""
    state = _ensure_scouting_state(session)
    current = float(state.get("budget") or DEFAULT_SCOUTING_BUDGET)
    uid = str(getattr(session, "user_team_id", "") or "")
    teams = getattr(session, "team_by_id", None) or {}
    if not uid or not isinstance(teams, Mapping) or teams.get(uid) is None:
        return current
    try:
        from services.league_governance import revenue_scouting_budget

        budget = float(revenue_scouting_budget(session, uid))
    except Exception:
        return current
    try:
        from services.espionage import covert_budget_bonus

        budget += float(covert_budget_bonus(session) or 0.0)
    except Exception:
        pass
    prize = getattr(session, "scouting_prize", None) or {}      # draft card, see draft_night
    if int(prize.get("season") or 0) == int(getattr(session, "season_calendar_year", 0) or 0):
        budget += float(prize.get("amount") or 0)
    state["budget"] = float(budget)
    state["budget_source"] = "revenue"
    return float(budget)


def _budget_quality_shift(session: FranchiseSession) -> float:
    """How far this desk sits from a $2.5M department, in scout-quality points."""
    state = getattr(session, "scouting_state", None)
    budget = DEFAULT_SCOUTING_BUDGET
    if isinstance(state, dict):
        try:
            budget = float(state.get("budget") or DEFAULT_SCOUTING_BUDGET)
        except (TypeError, ValueError):
            budget = DEFAULT_SCOUTING_BUDGET
    ratio = budget / float(DEFAULT_SCOUTING_BUDGET)
    from services.front_office import sharp

    return max(-16.0, min(20.0, (ratio - 1.0) * 22.0 + (sharp(session, "kids") - 0.6) * 18.0))


def _dept_speed(session: FranchiseSession) -> float:
    return max(0.82, min(1.28, 1.0 + _budget_quality_shift(session) / 50.0))


def _dept_accuracy(session: FranchiseSession) -> float:
    """Positive narrows the band. Negative widens it. Neither reveals the true overall."""
    shift = _budget_quality_shift(session)
    if shift >= 0:
        return min(0.22, shift / 70.0)
    return max(-0.18, shift / 80.0)


def _scout_pool(session: FranchiseSession) -> List[Dict[str, Any]]:
    """Procedural scout staff tied to franchise session (no fixed player identities)."""
    seed = abs(_stable_hash(str(session.session_id))) % 10_000
    regions = [
        ("North America", "NA"),
        ("Europe", "EU"),
        ("Scandinavia", "SCAND"),
        ("Russia / CIS", "CIS"),
        ("Goaltending", "G"),
    ]
    scouts: List[Dict[str, Any]] = []
    spec_map = {
        "North America": "USA / CHL / NCAA",
        "Europe": "Europe / CIS",
        "Scandinavia": "Scandinavia",
        "Russia / CIS": "Russia / CIS",
        "Goaltending": "Goaltending",
    }
    for i, (region, code) in enumerate(regions):
        sid = f"scout-{code.lower()}"
        quality = 68 + ((seed + i * 17) % 28)
        quality = int(max(55, min(95, quality + _budget_quality_shift(session))))
        speed_mult = 0.82 + (quality - 68) / 35.0
        speed_mult = round(speed_mult, 3)
        days_to_72 = int(round(DRAFT_OVR_REVEAL_THRESHOLD / max(0.15, PASSIVE_ASSIGNED_DAILY * speed_mult)))
        tier = "Elite" if quality >= 88 else "Strong" if quality >= 78 else "Average"
        firsts = ["Mike", "Sarah", "Erik", "Marc", "James", "Anna", "Tyler", "Lisa", "Dmitri", "Jonas", "Pekka", "Claire", "Owen", "Mats", "Rhea", "Viktor"]
        lasts = ["Brennan", "Chen", "Lindholm", "Dubois", "Okafor", "Kowalski", "Morrison", "Bergstrom", "Volkov", "Nyberg", "Laine", "Fontaine", "Hayes", "Sundin", "Patel", "Orlov"]
        person = f"{firsts[(seed + i * 5) % len(firsts)]} {lasts[(seed * 3 + i * 7) % len(lasts)]}"
        scouts.append(
            {
                "id": sid,
                "scout_id": sid,
                "name": person,
                "title": f"Regional Scout {code}",
                "role": "Pro Scout" if i else "Director of Amateur Scouting",
                "region": region,
                "country": "",
                "quality": quality,
                "rating": quality,
                "accuracy": int(max(50, min(97, quality + _dept_accuracy(session) * 40))),
                "evaluation_accuracy": int(max(50, min(97, quality + _dept_accuracy(session) * 40))),
                "workload": 0,
                "specialty": region,
                "specialization": spec_map.get(region, region),
                "speed_days_to_72": days_to_72,
                "speed_mult": speed_mult,
                "scout_tier": tier,
                "character_evaluation": min(95, quality + 4 + (seed % 7)),
            }
        )
    return scouts


def _prospect_overlay(state: Dict[str, Any], prospect_id: str) -> Dict[str, Any]:
    prospects = state.get("prospects") if isinstance(state.get("prospects"), dict) else {}
    row = prospects.get(prospect_id)
    return dict(row) if isinstance(row, dict) else {}


def _set_prospect_overlay(state: Dict[str, Any], prospect_id: str, patch: Dict[str, Any]) -> Dict[str, Any]:
    prospects = state.setdefault("prospects", {})
    cur = dict(prospects.get(prospect_id) or {})
    cur.update(patch)
    prospects[prospect_id] = cur
    return cur


def _scouted_pct(entry: Mapping[str, Any], overlay: Mapping[str, Any], month: Optional[int]) -> float:
    if overlay.get("scouted_percentage") is not None:
        return float(max(0.0, min(100.0, overlay["scouted_percentage"])))
    if entry.get("scouted_percentage") is not None:
        return float(max(0.0, min(100.0, entry["scouted_percentage"])))
    return 0.0


def _normalize_prospect(
    entry: Mapping[str, Any],
    overlay: Mapping[str, Any],
    month: Optional[int],
    session: Optional[FranchiseSession] = None,
) -> Dict[str, Any]:
    pid = str(entry.get("key") or entry.get("id") or "")
    country = str(entry.get("country") or "Unknown")
    region = str(entry.get("region") or "")
    if not region:
        cl = country.lower()
        if cl in ("canada", "united states", "usa", "us"):
            region = "North America"
        elif cl in ("sweden", "finland", "norway", "denmark"):
            region = "Scandinavia"
        elif cl in ("russia", "belarus", "kazakhstan"):
            region = "Russia / CIS"
        else:
            region = "Europe" if country not in ("Unknown", "") else "International"

    scouted = _scouted_pct(entry, overlay, month)
    priv = _private_record(session, pid)
    exact_ovr = scouted >= float(DRAFT_OVR_EXACT_THRESHOLD)
    try:
        true_ovr = float(priv.get("true_ovr")) if priv.get("true_ovr") is not None else None
    except (TypeError, ValueError):
        true_ovr = None
    if true_ovr is None and entry.get("true_ovr") is not None:
        try:
            true_ovr = float(entry.get("true_ovr"))
        except (TypeError, ValueError):
            true_ovr = None

    # Prefer the band the board already computed. Re-derive only from a server-side
    # true overall, seeded by the prospect id so the miss is not a function of the number.
    ovr_range = _coerce_ovr_range(entry.get("ovr_range")) or _coerce_ovr_range(
        entry.get("current_ovr_range")
    )
    if exact_ovr and true_ovr is not None:
        shown = round(true_ovr, 1)
        ovr_range = {"low": shown, "high": shown}
    elif ovr_range is None:
        if true_ovr is not None:
            ovr_range = _draft_ovr_range(true_ovr, scouted, pid)
        else:
            est = entry.get("current_ovr_estimate")
            if est is not None and scouted >= float(DRAFT_OVR_REVEAL_THRESHOLD):
                ovr_range = _draft_ovr_range(float(est), max(0.0, scouted - 20.0), pid)
            else:
                ovr_range = {"low": 0.0, "high": 0.0}
    floor = float(ovr_range["low"])

    traits = list(overlay.get("traits") or [])
    if not traits and entry.get("player_type"):
        traits = [str(entry.get("player_type"))]
    red_flags = list(overlay.get("red_flags") or [])
    notes = list(overlay.get("notes") or overlay.get("reports") or [])

    stock = str(overlay.get("draft_stock") or entry.get("stock_change") or "Stable")
    if isinstance(stock, (int, float)):
        stock = "Rising" if float(stock) > 1 else "Falling" if float(stock) < -1 else "Stable"

    true_skills = priv.get("skills") if isinstance(priv.get("skills"), dict) else {}
    if not true_skills:
        true_skills = {k: entry.get(k) for k in SKILL_KEYS if entry.get(k) is not None}
    skills, skill_bands = fog_skills(true_skills, scouted, pid)
    try:
        true_pot = float(priv.get("true_potential")) if priv.get("true_potential") is not None else None
    except (TypeError, ValueError):
        true_pot = None
    if true_pot is not None:
        upside, upside_range = fog_ceiling(true_pot, scouted, pid)
    else:
        try:
            upside = round(min(99.0, float(entry.get("potential_score") or 70)), 1)
        except (TypeError, ValueError):
            upside = 70.0
        board_range = entry.get("potential_range") if isinstance(entry.get("potential_range"), Mapping) else None
        upside_range = (
            {
                "low": round(float(board_range.get("low")), 1),
                "high": round(float(board_range.get("high")), 1),
            }
            if board_range and board_range.get("low") is not None and board_range.get("high") is not None
            else None
        )
    discovered = bool(overlay.get("miss_discovered"))

    out: Dict[str, Any] = {
        "id": pid,
        "key": pid,
        "name": str(entry.get("name") or "Unknown"),
        "position": str(entry.get("position") or "F"),
        "country": country,
        "region": region,
        "league": str(
            entry.get("league_display")
            or entry.get("league_code")
            or entry.get("league_name")
            or ""
        ),
        "league_code": str(entry.get("league_code") or ""),
        "league_name": str(entry.get("league_name") or ""),
        "league_display": str(entry.get("league_display") or ""),
        "team": str(entry.get("team_name") or ""),
        "team_name": str(entry.get("team_name") or ""),
        "team_id": str(entry.get("team_id") or ""),
        "age": int(entry.get("age") or 0),
        "rank": int(entry.get("rank") or 0),
        "scouted_percentage": round(scouted, 1),
        "scouted": round(scouted, 1),
        "upside": upside,
        "upside_range": upside_range,
        "floor": round(floor, 1),
        "ovr_range": ovr_range,
        "ovr_confidence": "exact" if exact_ovr else "range" if scouted >= float(DRAFT_OVR_REVEAL_THRESHOLD) else "fog",
        "ovr_revealed": bool(exact_ovr and true_ovr is not None),
        "risk": str(entry.get("risk") or "Medium"),
        "projection": str(entry.get("projection") or ""),
        "traits": traits,
        "red_flags": red_flags,
        "notes": notes,
        "skills": skills,
        "skill_bands": skill_bands,
        "watchlist": bool(
            overlay.get("watchlist")
            or entry.get("watchlist")
            or pid in (overlay.get("watchlist_ids") or [])
        ),
        "target": bool(overlay.get("target") or entry.get("target")),
        "do_not_draft": bool(overlay.get("do_not_draft") or entry.get("do_not_draft")),
        "assigned_scout": str(overlay.get("assigned_scout") or entry.get("assigned_scout") or ""),
        "spotlight": bool(overlay.get("spotlight"))
        or (session is not None and pid in _spotlight_ids(_ensure_scouting_state(session))),
        "public_miss_type": str(overlay.get("public_miss_type") or "") if discovered else "",
        "film_study_complete": bool(overlay.get("film_study_complete")),
        "evidence": [dict(x) for x in list(overlay.get("evidence") or [])[-18:] if isinstance(x, dict)],
        "miss_discovered": bool(overlay.get("miss_discovered")),
        "draft_stock": stock,
        "combine_status": str(overlay.get("combine_status") or "Not started"),
        "interview_status": str(overlay.get("interview_status") or "Not interviewed"),
        "dinner_status": str(overlay.get("dinner_status") or "Not scheduled"),
        "workout_status": str(overlay.get("workout_status") or "Not scheduled"),
        "medical_status": str(overlay.get("medical_status") or "Not reviewed"),
        "completed_actions": sorted(
            a for a, key in ONE_TIME_ACTIONS.items()
            if (overlay.get(key) is True) or str(overlay.get(key) or "") in ("Completed", "Cleared", "Concern")
        ),
        "file_status": (
            "Full file" if scouted >= 100.0
            else "OVR confirmed" if scouted >= float(DRAFT_OVR_EXACT_THRESHOLD)
            else "Strong OVR read" if scouted >= float(DRAFT_OVR_REVEAL_THRESHOLD)
            else "Scout assigned" if str(overlay.get("assigned_scout") or "").strip()
            else "Thin file"
        ),
        "handedness": str(entry.get("handedness") or ""),
        "height": entry.get("height"),
        "weight": entry.get("weight"),
    }
    if exact_ovr and true_ovr is not None:
        out["true_ovr"] = round(float(true_ovr), 1)

    for k in (
        "gp",
        "games_played",
        "goals",
        "assists",
        "points",
        "ppg",
        "points_per_game",
        "wins",
        "save_pct",
        "gaa",
        "shutouts",
        "pim",
        "production_context",
        "translation_risk",
        "scoring_environment",
        "league_difficulty",
        "production_adjusted_score",
        "league_scoring_profile",
        "actual_stats",
        "projected_stats",
        "stats_mode",
        "recent_form",
        "projected_gp",
        "projected_goals",
        "projected_assists",
        "projected_points",
        "projected_ppg",
        "stock_delta",
        "stock_label",
        "stock_trend",
        "stock_reason",
        "scouting_confidence",
        "preseason_rank",
        "previous_rank",
    ):
        if entry.get(k) is not None:
            out[k] = entry[k]

    prod_adj = entry.get("production_adjusted_score")
    trans = str(entry.get("translation_risk") or "")
    if trans == "High" and prod_adj is not None:
        out["risk"] = "High"
        if "Translation risk" not in red_flags:
            red_flags.append("Translation risk")
    elif trans == "Medium" and str(out.get("risk") or "") == "Medium" and prod_adj is not None:
        try:
            if float(prod_adj) < float(entry.get("ppg") or entry.get("points_per_game") or 0) * 0.55:
                out["risk"] = "Medium-High"
        except (TypeError, ValueError):
            pass

    ctx = str(entry.get("production_context") or "")
    if ctx in ("Risky scorer", "Boom/Bust", "Overager scoring"):
        if ctx not in traits:
            traits.append(ctx)
    out["traits"] = traits
    out["red_flags"] = red_flags
    if session is not None:
        state = _ensure_scouting_state(session)
        try:
            dedicated = float(overlay.get("scouted_percentage") or 0.0)
        except (TypeError, ValueError):
            dedicated = 0.0
        out["dedicated_scouted_percentage"] = round(dedicated, 1)
        out["scout_timeline"] = _scout_file_timeline(session, entry, overlay, state)
    return out


# Passive scouting only reads ids, region and rank from this list, and the Draft Class
# screen always rebuilds, so a six-week-old ranking is fine here. At 21 days the
# ~17s rebuild landed inside a sim every three weeks.
_BACKGROUND_ENTRIES_MAX_AGE_DAYS = 42


def _draft_entries(session: FranchiseSession, *, background: bool = False) -> List[Dict[str, Any]]:
    """Ranked draft class. ``background=True`` (the daily passive-scouting pass) may
    reuse the last ranked list for up to 42 days: a full rebuild costs ~16s and
    prospect growth invalidated it every few sim days. Screens always rebuild."""
    sim = getattr(session, "sim", None)
    rev = int(getattr(session, "_prospect_revision", 0) or 0)
    cur = int(getattr(session, "calendar_cursor", 0) or 0)
    # Class identity: a new class arrives at the draft, inside the same season year.
    # Phase is not part of it: preseason -> regular season kept the same class but
    # forced a ~20s full board rebuild on the first regular-season sim day.
    season = (
        int(getattr(session, "season_calendar_year", 0) or 0),
        bool(getattr(session, "draft_completed", False)),
    )
    cached = getattr(session, "_cached_draft_class_rankings", None)
    cached_rev = _int_attr(session, "_cached_draft_class_rankings_rev")
    if isinstance(cached, dict) and cached.get("entries") and cached_rev == rev:
        entries = list(cached.get("entries") or [])
        session._background_draft_entries = (cur, season, entries)
        return entries
    if background:
        held = getattr(session, "_background_draft_entries", None)
        if (
            isinstance(held, tuple) and len(held) == 3 and held[2]
            and held[1] == season
            and 0 <= cur - int(held[0]) < _BACKGROUND_ENTRIES_MAX_AGE_DAYS
        ):
            return list(held[2])
    board = get_cached_draft_class_rankings(session, sim)
    entries = list(board.get("entries") or [])
    session._background_draft_entries = (cur, season, entries)
    return entries


def get_scouting_prospects(session: FranchiseSession) -> Dict[str, Any]:
    # Prefer warm draft-board cache. Avoid a second full junior-stats sync when the
    # calendar line is already current — that sync was dominating Draft Class opens.
    iso = ""
    try:
        cal = getattr(session, "nhl_calendar", None) or []
        cur = int(getattr(session, "calendar_cursor", 0) or 0)
        if 0 <= cur < len(cal):
            iso = str(cal[cur].get("iso") or cal[cur].get("date") or "")
    except Exception:
        iso = ""
    last_iso = str(getattr(session, "_prospect_stats_synced_iso", "") or "")
    if not (iso and last_iso and iso == last_iso):
        ensure_prospect_stats_current_for_scouting(session)
    _sync_scouting_class(session, _ensure_scouting_state(session), _draft_entries(session))
    cached = getattr(session, "_cached_scouting_prospects_payload", None)
    if isinstance(cached, dict) and cached:
        return cached
    state = _ensure_scouting_state(session)
    ctx = _draft_franchise_date_context(session)
    month = ctx.get("month")
    entries = _draft_entries(session)
    ensure_scouting_markers(session, entries)
    prospects = [
        _normalize_prospect(e, _prospect_overlay(state, str(e.get("key") or "")), month, session)
        for e in entries
    ]
    message = None if prospects else "No draft-class prospects in the active universe yet."
    payload = {"prospects": prospects, "total": len(prospects), "message": message}
    session._cached_scouting_prospects_payload = payload
    return payload


def _projected_pick(session: FranchiseSession) -> int:
    """Where the user's first-round pick should land: worst record picks first."""
    uid = str(getattr(session, "user_team_id", "") or "")
    st = getattr(session, "standings", None)
    recs = getattr(st, "records", None) if st is not None else None
    if not isinstance(recs, dict) or uid not in recs:
        return 16
    rows = []
    for tid, rec in recs.items():
        try:
            pct = float(rec.point_pct()) if hasattr(rec, "point_pct") else 0.5
        except Exception:
            pct = 0.5
        rows.append((pct, str(tid)))
    if not any(int(getattr(r, "gp", 0) or 0) > 0 for r in recs.values()):
        return max(1, len(rows) // 2)
    rows.sort()
    for i, (_pct, tid) in enumerate(rows):
        if tid == uid:
            return i + 1
    return 16


def _team_standings_slot(session: FranchiseSession, team_id: str) -> Optional[int]:
    """Worst-record-first position of any club (1 = first pick), from live standings."""
    st = getattr(session, "standings", None)
    recs = getattr(st, "records", None) if st is not None else None
    if not isinstance(recs, dict) or str(team_id) not in recs:
        return None
    if not any(int(getattr(r, "gp", 0) or 0) > 0 for r in recs.values()):
        return None
    rows = []
    for tid, rec in recs.items():
        try:
            pct = float(rec.point_pct()) if hasattr(rec, "point_pct") else 0.5
        except Exception:
            pct = 0.5
        rows.append((pct, str(tid)))
    rows.sort()
    for i, (_pct, tid) in enumerate(rows):
        if tid == str(team_id):
            return i + 1
    return None


def _owned_picks(session: FranchiseSession, draft_year: int) -> List[Dict[str, Any]]:
    """The user's real picks for this draft, from the pick registry (traded picks
    included, traded-away picks excluded). Overall slot is the live draft order when
    it exists, otherwise an estimate from the original club's standings."""
    uid = str(getattr(session, "user_team_id", "") or "")
    sim = getattr(session, "sim", None)
    league = getattr(sim, "league", None) if sim is not None else getattr(session, "league", None)
    reg = getattr(league, "draft_pick_registry", None) or {}
    rows = list(reg.values()) if isinstance(reg, dict) else list(reg or [])
    n_teams = max(1, len(getattr(session, "team_by_id", {}) or {}) or 32)
    live: Dict[str, int] = {}
    for slot in list((getattr(session, "draft_state", None) or {}).get("draft_order") or []):
        if isinstance(slot, dict) and slot.get("pick_id"):
            try:
                live[str(slot["pick_id"])] = int(slot.get("overall_pick") or 0)
            except (TypeError, ValueError):
                pass
    out: List[Dict[str, Any]] = []
    for r in rows:
        if not isinstance(r, dict):
            continue
        try:
            yr = int(r.get("year") or 0)
            rnd = int(r.get("round") or 0)
        except (TypeError, ValueError):
            continue
        owner = str(r.get("current_owner_team_id") or r.get("original_team_id") or "")
        if yr != int(draft_year) or owner != uid or r.get("resolved"):
            continue
        orig = str(r.get("original_team_id") or owner)
        overall = live.get(str(r.get("pick_id") or ""))
        estimated = False
        if not overall:
            slot = _team_standings_slot(session, orig) or (n_teams // 2)
            overall = (rnd - 1) * n_teams + slot
            estimated = True
        team = (getattr(session, "team_by_id", {}) or {}).get(orig)
        out.append({
            "pick_id": r.get("pick_id"),
            "round": rnd,
            "overall": int(overall),
            "estimated": estimated,
            "original_team_id": orig,
            "via": None if orig == uid else str(getattr(team, "abbreviation", "") or getattr(team, "abbr", "") or getattr(team, "name", "") or orig),
        })
    out.sort(key=lambda x: (x["overall"], x["round"]))
    return out


def _draft_range_keys(entries: List[Mapping[str, Any]], pick: int, n_teams: int = 32) -> List[str]:
    """Prospects realistically there at the user's first two picks."""
    lo1, hi1 = max(1, pick - 6), pick + 12
    p2 = n_teams + pick
    lo2, hi2 = max(1, p2 - 8), p2 + 14
    out: List[str] = []
    for e in entries:
        r = int(e.get("rank") or 999)
        if lo1 <= r <= hi1 or lo2 <= r <= hi2:
            out.append(str(e.get("key") or e.get("id") or ""))
    return [k for k in out if k]


def action_cost_table(state: Mapping[str, Any]) -> Dict[str, Dict[str, int]]:
    """Server prices for every action × intensity (the UI shows these; the server charges them)."""
    out: Dict[str, Dict[str, int]] = {}
    for action in ACTION_SCOUTED_GAIN:
        out[action] = {
            k: int(round(_estimate_cost({"intensity": k}, action, state, n_targets=1)))
            for k in INTENSITY_MULT
        }
    return out


def _region_counts(entries: List[Mapping[str, Any]]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for e in entries or []:
        reg = str(e.get("region") or "") or _region_for_country(str(e.get("country") or ""))
        out[reg] = out.get(reg, 0) + 1
    return out


def get_scouting_state(session: FranchiseSession) -> Dict[str, Any]:
    state = _ensure_scouting_state(session)
    sync_desk_budget(session)
    entries = _draft_entries(session)
    _sync_scouting_class(session, state, entries)
    ctx = _draft_franchise_date_context(session)
    scouts = _scout_pool(session)
    prospects = state.get("prospects") if isinstance(state.get("prospects"), dict) else {}
    for sc in scouts:
        ids = {str(sc.get("id") or "").lower(), str(sc.get("name") or "").lower()}
        sc["workload"] = sum(
            1 for ov in prospects.values()
            if isinstance(ov, dict) and str(ov.get("assigned_scout") or "").strip().lower() in ids
        )
    cur = int(getattr(session, "calendar_cursor", 0) or 0)
    sy = int(getattr(session, "season_calendar_year", 2025) or 2025)
    month = ctx.get("month")
    pick = _projected_pick(session)
    try:
        _dy = sy + 1 if (month is None or month >= 7) else sy
        owned = _owned_picks(session, int(_dy))
    except Exception:
        owned = []
    budget = float(state.get("budget") or DEFAULT_SCOUTING_BUDGET)
    used = float(state.get("used_budget") or 0.0)
    revealed = sum(
        1 for ov in prospects.values()
        if isinstance(ov, dict) and float(ov.get("scouted_percentage") or 0) >= DRAFT_OVR_REVEAL_THRESHOLD
    )
    full = sum(1 for ov in prospects.values() if isinstance(ov, dict) and float(ov.get("scouted_percentage") or 0) >= 100.0)
    # Compact per-prospect flags so the client can rebuild stars / assignments on
    # screen open (the light franchise payload only carries prospect_count).
    _wl_ids = {str(x) for x in (state.get("watchlist") or [])}
    prospect_meta: Dict[str, Dict[str, Any]] = {}
    for _k, _ov in prospects.items():
        if not isinstance(_ov, dict):
            continue
        _a = str(_ov.get("assigned_scout") or "").strip()
        _w = bool(_ov.get("watchlist")) or str(_k) in _wl_ids
        if _a or _w or _ov.get("target") or _ov.get("do_not_draft") or _ov.get("topics"):
            prospect_meta[str(_k)] = {
                "watchlist": _w,
                "assigned_scout": _a or None,
                "target": bool(_ov.get("target")),
                "do_not_draft": bool(_ov.get("do_not_draft")),
                "topics": dict(_ov.get("topics") or {}),
                "file": round(float(_ov.get("scouted_percentage") or 0.0), 1),
            }
    for _k in _wl_ids:
        prospect_meta.setdefault(_k, {"watchlist": True, "assigned_scout": None, "target": False, "do_not_draft": False})

    return {
        **_map_payload(session, state, entries, scouts),
        "date": _calendar_iso(session, cur),
        "season": _season_label(session),
        "phase": _scouting_phase(session),
        "scouting_phase": _scouting_phase(session),
        "period_label": _draft_period_label(month),
        "draft_year": sy + 1 if (month is None or month >= 7) else sy,
        "weeks_until_draft": _weeks_until_draft_for(session, month),
        "intel_rules": _scouting_intel_rules(),
        "scouts": _decorate_scouts(session, state, scouts),
        "staff": scouts,
        "objective_catalog": [{"key": k, **v} for k, v in SCOUT_OBJECTIVES.items()],
        "objective_reports": list(reversed(list(state.get("objective_reports") or [])))[:20],
        "budget": budget,
        "used_budget": used,
        "budget_remaining": max(0.0, budget - used),
        "budget_ledger": _ledger_view(session, state),
        "action_costs": action_cost_table(state),
        "active_deployments": list(state.get("active_deployments") or []),
        "deployment_days": DEPLOYMENT_DAYS,
        "deployments_recalled": bool(state.pop("deployments_recalled", False)),
        "scout_spotlight": _spotlight_ids(state),
        "scout_reputation": round(float(state.get("scout_reputation") or 50.0), 1),
        "assignment_slot_limit": _assignment_slot_limit(state),
        "assignment_slots_used": _count_assigned_prospects(state),
        "assignment_cap_slots": int(state.get("assignment_cap_slots") or ASSIGNMENT_CAP_SLOTS_DEFAULT),
        "hidden_ceiling_pool_size": len(list(state.get("hidden_ceiling_pool") or [])),
        "discoveries": list(state.get("discoveries") or [])[-8:],
        "deployment_salary_per_week": DEPLOYMENT_SALARY_PER_WEEK,
        "deployment_price_step": DEPLOYMENT_PRICE_STEP,
        "price_multiplier": round(_deployment_cost_multiplier(state), 2),
        "region_costs": {
            _slug(r): int(round(
                _estimate_cost({"intensity": "normal"}, "region_sweep", state, n_targets=n)
                + _travel_cost(session, state, {
                    place_for(e) for e in entries
                    if _slug(str(e.get("region") or "") or _region_for_country(str(e.get("country") or ""))) == _slug(r)
                })
            ))
            for r, n in _region_counts(entries).items()
        },
        "budget_source": str(state.get("budget_source") or "default"),
        "trips": scouting_trip_catalog(session).get("trips"),
        "log": list(state.get("log") or [])[-SCOUTING_LOG_MAX:],
        "auto_manage": bool(state.get("auto_manage")),
        "prospect_meta": prospect_meta,
        "desk": {
            "projected_pick": (owned[0]["overall"] if owned else pick),
            "owned_picks": owned,
            "draft_range": _draft_range_keys(entries, pick, max(1, len(getattr(session, "team_by_id", {}) or {}) or 32)),
            "files_revealed": revealed,
            "files_full": full,
            "steps": [
                "Assign a scout to a prospect — his file grows every day.",
                f"At {int(DRAFT_OVR_REVEAL_THRESHOLD)}% you get a tight OVR read; at {int(DRAFT_OVR_EXACT_THRESHOLD)}% the exact number; at 100% the full file.",
                "Deep dives (interview, medical, film) add a one-time boost and extra intel.",
            ],
        },
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }


def _calendar_iso(session: FranchiseSession, cursor: int) -> str:
    cal = list(getattr(session, "nhl_calendar", None) or [])
    if 0 <= cursor < len(cal) and isinstance(cal[cursor], dict):
        return str(cal[cursor].get("iso") or cal[cursor].get("date") or "")
    return ""


def _aggregate_world(prospects: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_country: Dict[str, Dict[str, Any]] = {}
    for p in prospects:
        country = str(p.get("country") or "Unknown")
        cid = _slug(country)
        if cid not in by_country:
            by_country[cid] = {
                "id": cid,
                "name": country,
                "region": str(p.get("region") or ""),
                "prospect_count": 0,
                "scouted_sum": 0.0,
            }
        by_country[cid]["prospect_count"] += 1
        by_country[cid]["scouted_sum"] += float(p.get("scouted_percentage") or 0)

    countries: List[Dict[str, Any]] = []
    for cid, row in sorted(by_country.items(), key=lambda x: -x[1]["prospect_count"]):
        cnt = max(1, row["prospect_count"])
        avg = row["scouted_sum"] / cnt
        seed = abs(_stable_hash(cid)) % 1000
        sweep_gain = float(ACTION_SCOUTED_GAIN["region_sweep"])
        passive_daily = float(PASSIVE_REGION_DAILY)
        pc = int(row["prospect_count"])
        countries.append(
            {
                "id": cid,
                "name": row["name"],
                "region": row["region"],
                "prospect_count": pc,
                "scouted_average": round(avg, 1),
                "cost": 35_000 + pc * 4_500 + (seed % 12) * 1_000,
                "effort": min(95, 40 + pc * 3 + (seed % 20)),
                "difficulty": min(90, 25 + (seed % 40)),
                "safety_risk": 0,
                "political_risk": 0,
                "corruption_risk": min(35, seed % 30),
                "travel_notes": [],
                "deploy_sweep_gain_pct": sweep_gain,
                "deploy_passive_daily_pct": passive_daily,
                "deploy_roi_label": (
                    f"{pc} prospects · +{sweep_gain:.0f}% each now · +{passive_daily:.2f}%/day passive"
                ),
            }
        )

    by_region: Dict[str, Dict[str, Any]] = {}
    for c in countries:
        reg = str(c.get("region") or "International")
        rid = _slug(reg)
        if rid not in by_region:
            by_region[rid] = {
                "id": rid,
                "name": reg,
                "prospect_count": 0,
                "country_count": 0,
                "scouted_sum": 0.0,
            }
        by_region[rid]["prospect_count"] += int(c["prospect_count"])
        by_region[rid]["country_count"] += 1
        by_region[rid]["scouted_sum"] += float(c["scouted_average"]) * int(c["prospect_count"])

    regions: List[Dict[str, Any]] = []
    for rid, row in sorted(by_region.items(), key=lambda x: -x[1]["prospect_count"]):
        cnt = max(1, row["prospect_count"])
        sweep_gain = float(ACTION_SCOUTED_GAIN["region_sweep"])
        passive_daily = float(PASSIVE_REGION_DAILY)
        pc = int(row["prospect_count"])
        regions.append(
            {
                "id": rid,
                "name": row["name"],
                "prospect_count": pc,
                "country_count": row["country_count"],
                "scouted_average": round(row["scouted_sum"] / cnt, 1),
                "deploy_sweep_gain_pct": sweep_gain,
                "deploy_passive_daily_pct": passive_daily,
                "deploy_roi_label": (
                    f"{pc} prospects · +{sweep_gain:.0f}% each now · +{passive_daily:.2f}%/day passive"
                ),
            }
        )

    return {"countries": countries, "regions": regions}


def get_scouting_world(session: FranchiseSession) -> Dict[str, Any]:
    cached = getattr(session, "_cached_scouting_world_payload", None)
    if isinstance(cached, dict) and cached:
        return cached
    prospects_payload = get_scouting_prospects(session)
    prospects = prospects_payload.get("prospects") or []
    world = _aggregate_world(prospects)
    ctx = _draft_franchise_date_context(session)
    world["generated_at"] = ctx.get("generated_at")
    world["message"] = prospects_payload.get("message")
    world["intel_rules"] = _scouting_intel_rules()
    session._cached_scouting_world_payload = world
    return world


def get_scouting_assignments(session: FranchiseSession) -> Dict[str, Any]:
    """Active = prospects a scout is assigned to right now; completed = the action log.

    (Every action used to be logged as "completed", so nothing was ever active and
    Cancel had nothing to cancel.)"""
    state = _ensure_scouting_state(session)
    entries = {str(e.get("key") or ""): e for e in _draft_entries(session)}
    prospects = state.get("prospects") if isinstance(state.get("prospects"), dict) else {}
    active: List[Dict[str, Any]] = []
    for pid, ov in prospects.items():
        if not isinstance(ov, dict):
            continue
        scout = str(ov.get("assigned_scout") or "").strip()
        if not scout or pid not in entries:
            continue
        sc = _scout_lookup(session, scout)
        e = entries[pid]
        pct = float(ov.get("scouted_percentage") or 0.0)
        active.append({
            "id": f"assign:{pid}",
            "assignment_id": f"assign:{pid}",
            "scout_id": (sc or {}).get("id") or scout,
            "scout_name": (sc or {}).get("name") or scout,
            "target_type": "player",
            "target_id": pid,
            "prospect_name": str(e.get("name") or ""),
            "rank": int(e.get("rank") or 0),
            "action": "assigned_scout",
            "status": "active",
            "progress": round(pct, 1),
            "cost": 0.0,
        })
    active.sort(key=lambda a: a["rank"] or 999)
    completed = [a for a in list(state.get("assignments") or []) if str(a.get("status")) != "active"]
    return {"assignments": active + completed, "active": active, "completed": completed}


def _resolve_action(body: Mapping[str, Any], route_action: str) -> str:
    action = str(body.get("action") or route_action or "player_focus").lower().replace("-", "_")
    action = ACTION_ALIASES.get(action, action)
    if action in ACTION_SCOUTED_GAIN:
        return action
    if route_action in ACTION_SCOUTED_GAIN:
        return route_action
    return "player_focus"


def _estimate_cost(
    body: Mapping[str, Any],
    action: str,
    state: Optional[Mapping[str, Any]] = None,
    *,
    n_targets: int = 1,
) -> float:
    """Server-side price. The client's ``estimated_cost`` is ignored (it used to be
    charged as sent, so a client could scout for $0). Bulk sweeps add a small
    per-prospect cost on top of the trip."""
    base = 18_000.0 + ACTION_SCOUTED_GAIN.get(action, 8.0) * 2_200.0
    trip = SCOUTING_TRIPS.get(action)
    if trip is not None:
        base = float(trip["base"]) + min(int(n_targets), int(trip["per_cap"])) * float(trip["per"])
    elif action == "region_sweep":
        # Coverage is a flat crew cost plus a little per prospect, capped. It used to be
        # $1,500 per prospect uncapped: one North America sweep (~600 players) cost ~$960K.
        base = REGION_SWEEP_BASE + min(int(n_targets), REGION_SWEEP_PER_CAP) * REGION_SWEEP_PER_PROSPECT
    elif str(body.get("target_type") or "").lower() in ("players", "prospects") and n_targets > 1:
        # A hand-picked group trip: each extra prospect costs a bit over half a solo visit.
        base *= 1.0 + 0.55 * (int(n_targets) - 1)
    elif n_targets > 1:
        base += (int(n_targets) - 1) * 1_500.0
    cost = base * _intensity_mult(str(body.get("intensity") or "normal"))
    if state is not None:
        cost *= _deployment_cost_multiplier(state)
    return cost


def _apply_to_targets(
    session: FranchiseSession,
    state: Dict[str, Any],
    body: Mapping[str, Any],
    action: str,
    *,
    cancel: bool = False,
    dry_run: bool = False,
) -> Tuple[List[str], float]:
    """Returns (affected_prospect_ids, cost). ``dry_run`` resolves targets and price
    without touching any file (the budget is checked before anything is applied)."""
    ctx = _draft_franchise_date_context(session)
    month = ctx.get("month")
    entries = _draft_entries(session)
    entry_by_key = {str(e.get("key")): e for e in entries if e.get("key")}

    target_type = str(body.get("target_type") or "player").lower()
    target_id = str(
        body.get("target_id")
        or body.get("prospect_id")
        or body.get("player_id")
        or (body.get("context") or {}).get("prospect_id")
        or ""
    )
    country_id = str(
        body.get("country_id")
        or (body.get("context") or {}).get("country_id")
        or ""
    )

    bulk_ids = body.get("target_ids") or (body.get("context") or {}).get("target_ids")
    affected: List[str] = []
    if target_type in ("players", "prospects") and isinstance(bulk_ids, (list, tuple)):
        seen_ids: set = set()
        for raw in list(bulk_ids)[:40]:
            k = str(raw)
            if k in entry_by_key and k not in seen_ids:
                seen_ids.add(k)
                affected.append(k)
    elif target_type in ("player", "prospect") and target_id:
        affected = [target_id] if target_id in entry_by_key else []
    elif target_type == "country" and country_id:
        for e in entries:
            if _slug(str(e.get("country") or "")) == country_id:
                affected.append(str(e.get("key")))
    elif target_type == "region" and target_id:
        want = _slug(target_id)
        for e in entries:
            reg = str(e.get("region") or "") or _region_for_country(str(e.get("country") or ""))
            if _slug(reg) == want:
                affected.append(str(e.get("key")))
    elif action == "region_sweep" and country_id:
        for e in entries:
            if _slug(str(e.get("country") or "")) == country_id:
                affected.append(str(e.get("key")))

    trip = SCOUTING_TRIPS.get(action)
    if trip is not None:
        affected = _trip_targets(session, state, action, trip, entries, body, month)
    elif not affected and target_id and target_id in entry_by_key:
        affected = [target_id]

    # One-time deep dives: a second interview / medical / workout adds nothing.
    status_key = ONE_TIME_ACTIONS.get(action)
    if status_key and not cancel:
        def _done(pid: str) -> bool:
            v = _prospect_overlay(state, pid).get(status_key)
            return v is True or str(v or "") in ("Completed", "Cleared", "Concern")
        affected = [pid for pid in affected if not _done(pid)]

    cost = 0.0 if cancel else _estimate_cost(body, action, state, n_targets=max(1, len(affected)))
    if not cancel and affected and action not in REMOTE_ACTIONS:
        # Distance matters: a visit in the next town and one in Moscow are not the same bill.
        cost += _travel_cost(session, state, {place_for(entry_by_key.get(p) or {}) for p in affected})
    gain = 0.0 if cancel else ACTION_SCOUTED_GAIN.get(action, 8.0) * _intensity_mult(str(body.get("intensity") or "normal"))

    if action == "film_study" and not cancel:
        if target_type in ("player", "prospect") and target_id:
            if not _film_study_eligible(state, target_id):
                return [], 0.0
        else:
            return [], 0.0

    if dry_run:
        return affected, cost

    gains_out: List[Dict[str, Any]] = []
    state["_last_gains"] = gains_out
    for pid in affected:
        entry = entry_by_key.get(pid) or {}
        overlay = _prospect_overlay(state, pid)
        if cancel:
            continue
        current = _scouted_pct(entry, overlay, month)
        if trip is not None:
            # A trip only starts or deepens a file up to its own ceiling.
            new_pct = max(current, min(float(trip["file_cap"]), current + gain))
        else:
            new_pct = min(100.0, current + gain)
        gains_out.append({
            "id": pid,
            "name": str(entry.get("name") or ""),
            "rank": int(entry.get("rank") or 0),
            "before": round(current, 1),
            "after": round(new_pct, 1),
            "unlock": _milestone_for(current, new_pct),
        })
        patch: Dict[str, Any] = {
            "scouted_percentage": round(new_pct, 1),
            "scouted_bonus": float(overlay.get("scouted_bonus") or 0.0) + max(0.0, new_pct - current),
        }
        note = f"{action.replace('_', ' ').title()} completed (+{round(new_pct - current, 1)}% coverage)."
        notes = list(overlay.get("notes") or [])
        notes.append(note)
        patch["notes"] = notes[-12:]

        if action == "interview":
            patch["interview_status"] = "Completed"
        elif action == "dinner":
            patch["dinner_status"] = "Completed"
        elif action == "combine":
            patch["combine_status"] = "Completed"
        elif action == "private_workout":
            patch["workout_status"] = "Completed"
        elif action == "medical_review":
            # The medical actually reports something now (it only ever said "cleared").
            flags = [f for f in list(overlay.get("red_flags") or []) if not str(f).startswith("Medical")]
            durability = entry.get("durability") or entry.get("injury_resistance")
            injury_prone = bool(entry.get("injury_prone") or entry.get("injury_history"))
            concern = injury_prone or (durability is not None and float(durability) < 58)
            if concern:
                flags.append("Medical concern: durability / injury history")
                patch["medical_status"] = "Concern"
            else:
                patch["medical_status"] = "Cleared"
            patch["red_flags"] = flags
        elif action == "character_check":
            traits = list(overlay.get("traits") or [])
            traits.append("Character profile updated")
            patch["traits"] = traits[-8:]
        elif action == "film_study":
            _apply_film_study_reveals(entry, patch, session=session, prospect_id=pid)
        try:
            _add_evidence(session, state, pid, entry, action, patch)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)

        _set_prospect_overlay(state, pid, patch)
        _maybe_award_discovery(session, state, pid, {**overlay, **patch}, entry, new_pct)

    if action == "region_sweep":
        if target_type == "country" and country_id:
            _register_coverage_deployment(state, session, kind="country", deploy_id=country_id)
        elif target_type == "region" and target_id:
            _register_coverage_deployment(state, session, kind="region", deploy_id=target_id)
        elif country_id:
            _register_coverage_deployment(state, session, kind="country", deploy_id=country_id)

    return affected, cost


def _trip_targets(
    session: FranchiseSession,
    state: Mapping[str, Any],
    action: str,
    trip: Mapping[str, Any],
    entries: List[Mapping[str, Any]],
    body: Mapping[str, Any],
    month: Optional[int],
    pct_map: Optional[Dict[str, float]] = None,
) -> List[str]:
    """Prospects a bulk trip covers. Files already at the trip's ceiling are skipped
    (and not charged for)."""
    cap = float(trip["file_cap"])

    def _pct(e: Mapping[str, Any]) -> float:
        key = str(e.get("key") or "")
        if pct_map is not None and key in pct_map:
            return pct_map[key]
        return _scouted_pct(e, _prospect_overlay(state, key), month)

    target = str(body.get("target_id") or body.get("league") or body.get("position") or "").strip()
    picked: List[Mapping[str, Any]] = []
    if action == "board_tour":
        picked = list(entries)
    elif action == "showcase_circuit":
        top_n = int(trip.get("top_n") or 96)
        picked = [e for e in entries if 0 < int(e.get("rank") or 999) <= top_n]
    elif action == "league_tour":
        want = target.upper()
        picked = [
            e for e in entries
            if want and want in (str(e.get("league_code") or "").upper(), str(e.get("league") or "").upper())
        ]
    elif action == "draft_range_trip":
        pick = _projected_pick(session)
        keys = set(_draft_range_keys(entries, pick, max(1, len(getattr(session, "team_by_id", {}) or {}) or 32)))
        picked = [e for e in entries if str(e.get("key")) in keys]
    elif action == "position_sweep":
        want = target.upper()
        groups = {"F": ("C", "LW", "RW", "F", "W"), "W": ("LW", "RW", "W"), "D": ("D", "LD", "RD"), "G": ("G",)}
        allowed = groups.get(want, (want,))
        picked = [e for e in entries if want and str(e.get("position") or "").upper() in allowed]
    elif action == "sleeper_hunt":
        min_rank = int(trip.get("min_rank") or 100)
        max_sc = float(trip.get("max_scouted") or 25.0)
        for e in entries:
            if int(e.get("rank") or 999) < min_rank:
                continue
            if _pct(e) <= max_sc:
                picked.append(e)
    out: List[str] = []
    for e in picked:
        key = str(e.get("key") or "")
        if not key:
            continue
        if _pct(e) >= cap:
            continue
        out.append(key)
    return out


def scouting_trip_catalog(session: FranchiseSession) -> Dict[str, Any]:
    """Trips with live prices and how many files each would move today."""
    state = _ensure_scouting_state(session)
    entries = _draft_entries(session)
    month = _draft_franchise_date_context(session).get("month")
    leagues: Dict[str, int] = {}
    league_label: Dict[str, str] = {}
    pct_map: Dict[str, float] = {}
    for e in entries:
        code = str(e.get("league_code") or e.get("league") or "")
        if code:
            leagues[code] = leagues.get(code, 0) + 1
            league_label.setdefault(code, str(e.get("league") or e.get("league_display") or code))
        key = str(e.get("key") or "")
        if key:
            pct_map[key] = _scouted_pct(e, _prospect_overlay(state, key), month)
    by_key = {str(e.get("key") or ""): e for e in entries}

    def _price(action: str, tgt: List[str]) -> int:
        travel = _travel_cost(session, state, {place_for(by_key.get(p) or {}) for p in tgt}) if tgt else 0.0
        return int(round(_estimate_cost({"intensity": "normal"}, action, state, n_targets=max(1, len(tgt))) + travel))

    trips = []
    for action, trip in SCOUTING_TRIPS.items():
        options: List[Dict[str, Any]] = []
        if action == "league_tour":
            for code, n in sorted(leagues.items(), key=lambda kv: -kv[1]):
                tgt = _trip_targets(session, state, action, trip, entries, {"target_id": code}, month, pct_map)
                options.append({
                    "id": code, "label": league_label.get(code, code), "prospects": n, "files": len(tgt),
                    "cost": _price(action, tgt),
                })
        elif action == "position_sweep":
            for code, label in (("F", "Forwards"), ("D", "Defence"), ("G", "Goalies")):
                tgt = _trip_targets(session, state, action, trip, entries, {"target_id": code}, month, pct_map)
                options.append({
                    "id": code, "label": label, "files": len(tgt),
                    "cost": _price(action, tgt),
                })
        tgt = [] if options else _trip_targets(session, state, action, trip, entries, {}, month, pct_map)
        trips.append({
            "id": action,
            "label": trip["label"],
            "blurb": trip["blurb"],
            "gain": ACTION_SCOUTED_GAIN.get(action, 0.0),
            "file_cap": trip["file_cap"],
            "files": len(tgt),
            "cost": _price(action, tgt) if not options else None,
            "options": options,
        })
    return {"trips": trips, "intensity_mult": dict(INTENSITY_MULT)}


def _upsert_assignment(
    state: Dict[str, Any],
    body: Mapping[str, Any],
    action: str,
    cost: float,
    affected: List[str],
    *,
    status: str = "active",
) -> Dict[str, Any]:
    assignments: List[Dict[str, Any]] = list(state.get("assignments") or [])
    aid = str(body.get("assignment_id") or uuid.uuid4())
    row = {
        "id": aid,
        "assignment_id": aid,
        "scout_id": body.get("scout_id"),
        "target_type": body.get("target_type") or ("player" if affected else "country"),
        "target_id": body.get("target_id") or (affected[0] if affected else ""),
        "action": action,
        "intensity": body.get("intensity") or "normal",
        "status": status,
        "progress": 100.0 if status == "completed" else min(95.0, 20.0 + len(affected) * 4),
        "cost": cost,
        "estimated_cost": cost,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "affected_prospects": affected,
        "context": body.get("context") or {},
    }
    replaced = False
    for i, a in enumerate(assignments):
        if str(a.get("id")) == aid:
            assignments[i] = row
            replaced = True
            break
    if not replaced:
        assignments.append(row)
    state["assignments"] = assignments[-80:]
    return row


def _apply_scouting_meta_patch(
    session: FranchiseSession,
    state: Dict[str, Any],
    body: Mapping[str, Any],
) -> Optional[Dict[str, Any]]:
    ctx = body.get("context") if isinstance(body.get("context"), dict) else {}
    meta_patch = body.get("meta_patch")
    if not isinstance(meta_patch, dict):
        meta_patch = ctx.get("meta_patch") if isinstance(ctx.get("meta_patch"), dict) else None
    meta_only = bool(body.get("meta_only") or ctx.get("meta_only"))
    if not meta_only or not isinstance(meta_patch, dict):
        return None

    bulk_ids = body.get("prospect_ids") or ctx.get("prospect_ids")
    if isinstance(bulk_ids, (list, tuple)) and bulk_ids and not body.get("_bulk_inner"):
        # Bulk shortlist / assign: apply the same patch to each prospect, report once.
        done, failed, last_msg = 0, 0, ""
        for raw_pid in list(bulk_ids)[:80]:
            sub = {"prospect_id": str(raw_pid), "meta_only": True, "meta_patch": dict(meta_patch), "_bulk_inner": True}
            res = _apply_scouting_meta_patch(session, state, sub) or {}
            if res.get("ok"):
                done += 1
            else:
                failed += 1
                last_msg = str(res.get("message") or "")
        msg = f"Updated {done} prospect{'s' if done != 1 else ''}."
        if done and "assigned_scout" in meta_patch and str(meta_patch.get("assigned_scout") or "").strip():
            _log_scouting(session, state, "assign", f"Scouts assigned to {done} prospect{'s' if done != 1 else ''} — files grow daily", count=done)
        elif done and "watchlist" in meta_patch:
            _log_scouting(
                session, state, "shortlist",
                f"{'Added' if meta_patch.get('watchlist') else 'Removed'} {done} prospect{'s' if done != 1 else ''} {'to' if meta_patch.get('watchlist') else 'from'} your shortlist",
                count=done,
            )
        if failed:
            msg += f" {failed} skipped" + (f" — {last_msg}" if last_msg else ".")
        return {
            "ok": done > 0,
            "message": msg,
            "updated": done,
            "skipped": failed,
            "prospects": get_scouting_prospects(session).get("prospects"),
            "used_budget": float(state.get("used_budget") or 0.0),
            "scout_spotlight": _spotlight_ids(state),
        }

    pid = str(
        body.get("prospect_id")
        or body.get("player_id")
        or body.get("target_id")
        or ctx.get("prospect_id")
        or ""
    )
    if not pid:
        return {"ok": False, "message": "meta_patch requires prospect_id."}

    allowed = {
        "watchlist",
        "target",
        "spotlight",
        "do_not_draft",
        "assigned_scout",
        "requested_reports",
        "traits",
        "notes",
        "red_flags",
        "combine_status",
        "interview_status",
        "dinner_status",
        "draft_stock",
    }
    patch = {k: v for k, v in meta_patch.items() if k in allowed}
    if not patch:
        return {"ok": False, "message": "meta_patch contained no allowed fields."}

    overlay_before = _prospect_overlay(state, pid)
    if patch.get("spotlight"):
        rank = 999
        for e in _draft_entries(session):
            if str(e.get("key") or "") == pid:
                rank = int(e.get("rank") or 999)
                break
        if rank < SPOTLIGHT_MIN_RANK:
            return {
                "ok": False,
                "message": f"Scout Spotlight is for rank {SPOTLIGHT_MIN_RANK}+ sleepers only.",
            }
        spotlight = _spotlight_ids(state)
        if pid not in spotlight and len(spotlight) >= SPOTLIGHT_MAX_TARGETS:
            return {
                "ok": False,
                "message": f"Scout Spotlight full ({SPOTLIGHT_MAX_TARGETS} slots). Remove one first.",
            }
        if pid not in spotlight:
            spotlight.append(pid)
        state["scout_spotlight"] = spotlight[:SPOTLIGHT_MAX_TARGETS]
        patch["spotlight"] = True
    elif patch.get("spotlight") is False:
        state["scout_spotlight"] = [x for x in _spotlight_ids(state) if x != pid]
        patch["spotlight"] = False

    if str(patch.get("assigned_scout") or "").strip().lower() == "auto":
        # "Assign a scout" from the UI: pick the right specialist automatically.
        entry = next((e for e in _draft_entries(session) if str(e.get("key") or "") == pid), {})
        load: Dict[str, int] = {}
        for ov in (state.get("prospects") or {}).values():
            if isinstance(ov, dict) and str(ov.get("assigned_scout") or "").strip():
                k = str(ov.get("assigned_scout")).strip()
                load[k] = load.get(k, 0) + 1
        patch["assigned_scout"] = str(_best_scout_for(session, entry, load).get("id") or "scout-na")

    if patch.get("assigned_scout") and str(patch.get("assigned_scout") or "").strip():
        # A hand-picked assignment is a full manual file (no auto-staff cap).
        patch["auto_assigned"] = False
        if not str(overlay_before.get("assigned_scout") or "").strip():
            if _count_assigned_prospects(state) >= _assignment_slot_limit(state):
                return {
                    "ok": False,
                    "message": (
                        "Assignment cap reached — each extra slot beyond the free tier "
                        "consumes a prospect cap slot. Clear a scout or raise cap slots."
                    ),
                }
            try:
                current = float(overlay_before.get("scouted_percentage") or 0.0)
            except (TypeError, ValueError):
                current = 0.0
            patch["scouted_percentage"] = round(
                min(100.0, max(current, current + PASSIVE_ASSIGN_KICKSTART)),
                1,
            )
            patch["assigned_at_cursor"] = int(getattr(session, "calendar_cursor", 0) or 0)
        elif overlay_before.get("assigned_at_cursor") is None:
            patch["assigned_at_cursor"] = int(getattr(session, "calendar_cursor", 0) or 0)
        # Switching scouts keeps the existing 14-day full-file clock.
    elif "assigned_scout" in patch and not str(patch.get("assigned_scout") or "").strip():
        patch["assigned_at_cursor"] = None

    _set_prospect_overlay(state, pid, patch)
    invalidate_session_payload_caches(session, "scouting_meta")
    if patch.get("watchlist"):
        watchlist = list(state.get("watchlist") or [])
        if pid not in watchlist:
            watchlist.append(pid)
        state["watchlist"] = watchlist
    elif patch.get("watchlist") is False:
        state["watchlist"] = [x for x in list(state.get("watchlist") or []) if str(x) != pid]

    if body.get("_bulk_inner"):
        return {"ok": True, "message": "Scouting metadata updated.", "assigned": str(patch.get("assigned_scout") or "")}
    if str(patch.get("assigned_scout") or "").strip() and not str(overlay_before.get("assigned_scout") or "").strip():
        sc = _scout_lookup(session, str(patch.get("assigned_scout"))) or {}
        entry = next((e for e in _draft_entries(session) if str(e.get("key") or "") == pid), {})
        _log_scouting(
            session, state, "assign",
            f"{sc.get('name') or 'A scout'} assigned to {entry.get('name') or 'a prospect'} — file grows daily",
            scout=str(sc.get("name") or ""), prospect_id=pid,
        )
    return {
        "ok": True,
        "message": "Scouting metadata updated.",
        "prospects": get_scouting_prospects(session).get("prospects"),
        "used_budget": float(state.get("used_budget") or 0.0),
        "scout_reputation": round(float(state.get("scout_reputation") or 50.0), 1),
        "scout_spotlight": _spotlight_ids(state),
    }


def apply_scouting_command(
    session: FranchiseSession,
    body: Mapping[str, Any],
    route_action: str,
) -> Dict[str, Any]:
    state = _ensure_scouting_state(session)
    if str(body.get("action") or "") == "set_objective":
        ctx = body.get("context") if isinstance(body.get("context"), dict) else {}
        return set_scout_objective(session, str(body.get("scout_id") or ctx.get("scout_id") or ""), str(ctx.get("objective") or body.get("target_id") or ""))
    if str(body.get("action") or "") in ("pin_scout", "recall_scout", "scout_topic"):
        ctx = body.get("context") if isinstance(body.get("context"), dict) else {}
        act = str(body.get("action"))
        if act == "pin_scout":
            return pin_scout(session, str(body.get("scout_id") or ""), str(ctx.get("place") or ""), str(ctx.get("brief") or "best"))
        if act == "recall_scout":
            return recall_scout(session, str(body.get("scout_id") or ""))
        return scout_topic(session, str(body.get("prospect_id") or ""), str(ctx.get("topic") or ""))
    meta_result = _apply_scouting_meta_patch(session, state, body)
    if meta_result is not None:
        return meta_result

    action = _resolve_action(body, POST_ROUTE_ACTION.get(route_action, route_action))

    if action == "film_study":
        pid = str(
            body.get("prospect_id")
            or body.get("player_id")
            or body.get("target_id")
            or (body.get("context") or {}).get("prospect_id")
            or ""
        )
        if not pid or not _film_study_eligible(state, pid):
            return {
                "ok": False,
                "message": "Film study requires an assigned scout or watchlist slot (4 hours).",
            }

    if route_action == "cancel":
        aid = str(body.get("assignment_id") or "")
        if aid.startswith("assign:"):
            pid = aid.split(":", 1)[1]
            _set_prospect_overlay(state, pid, {"assigned_scout": "", "assigned_at_cursor": None})
            invalidate_session_payload_caches(session, "scouting_meta")
        for a in state.get("assignments") or []:
            if str(a.get("id")) == aid:
                a["status"] = "cancelled"
        return {
            "ok": True,
            "message": "Scouting assignment cancelled.",
            "assignments": state.get("assignments"),
        }

    _sync_scouting_class(session, state, _draft_entries(session))
    sync_desk_budget(session)
    # Resolve targets and price first; nothing is applied until the budget clears.
    affected, cost = _apply_to_targets(session, state, body, action, dry_run=True)
    if action == "film_study" and not affected:
        return {
            "ok": False,
            "message": "Film study requires an assigned scout or watchlist slot (4 hours).",
        }
    if not affected:
        status_key = ONE_TIME_ACTIONS.get(action)
        return {
            "ok": False,
            "message": (
                f"{action.replace('_', ' ').title()} is already done for this prospect."
                if status_key else "No prospects matched that target — nothing was charged."
            ),
        }
    budget = float(state.get("budget") or DEFAULT_SCOUTING_BUDGET)
    used = float(state.get("used_budget") or 0.0)
    if used + cost > budget and cost > 0:
        return {
            "ok": False,
            "message": (
                f"Not enough scouting budget: this costs ${cost:,.0f} and ${max(0.0, budget - used):,.0f} is left. "
                "Try a lighter intensity."
            ),
        }

    affected, cost = _apply_to_targets(session, state, body, action)
    state["used_budget"] = used + cost
    if cost > 0:
        _led = state.setdefault("budget_ledger", [])
        _led.append({"day": int(getattr(session, "calendar_cursor", 0) or 0),
                     "label": str((SCOUTING_TRIPS.get(action) or {}).get("label") or action.replace("_", " ").title()),
                     "amount": -int(round(cost))})
        state["budget_ledger"] = _led[-40:]
    gains = list(state.pop("_last_gains", None) or [])
    unlocked = [g for g in gains if g.get("unlock")]
    label = action.replace("_", " ")
    if action == "region_sweep":
        label = "Coverage deployed"
    elif action == "player_focus":
        label = "Scout visit"
    elif action in SCOUTING_TRIPS:
        label = str(SCOUTING_TRIPS[action]["label"])
    who = gains[0]["name"] if len(gains) == 1 else f"{len(gains)} prospects"
    avg_gain = round(sum(g["after"] - g["before"] for g in gains) / len(gains), 1) if gains else 0.0
    text = f"{label.capitalize()}: {who} (+{avg_gain}% file{' each' if len(gains) > 1 else ''})"
    if unlocked:
        text += f" · {len(unlocked)} unlocked {unlocked[0]['unlock']}" if len(unlocked) > 1 else f" · unlocked {unlocked[0]['unlock']}"
    _log_scouting(
        session, state, "action", text,
        action=action, cost=int(round(cost)), count=len(gains),
        gains=sorted(gains, key=lambda g: g.get("rank") or 999)[:8],
    )
    assignment = _upsert_assignment(state, body, action, cost, affected, status="completed")
    invalidate_session_payload_caches(session, "scouting_action")

    return {
        "ok": True,
        "message": f"Scouting action applied to {len(affected)} prospect(s).",
        "assignment": assignment,
        "assignments": state.get("assignments"),
        "prospects": get_scouting_prospects(session).get("prospects"),
        "used_budget": state["used_budget"],
    }


def _best_scout_for(session: FranchiseSession, entry: Mapping[str, Any], load: Dict[str, int]) -> Dict[str, Any]:
    """Region / goalie specialist first, then the better scout, then the lighter load."""
    best = None
    for sc in _scout_pool(session):
        base = float(sc.get("speed_mult") or 1.0)
        mult = _scout_speed_mult(session, str(sc.get("id")), entry)
        specialist = mult > base + 1e-9
        # Specialists first; spread files so one scout doesn't carry the whole list.
        score = (1 if specialist else 0, mult - 0.03 * load.get(str(sc.get("id")), 0))
        if best is None or score > best[0]:
            best = (score, sc)
    return best[1] if best else {"id": "", "name": ""}


def auto_assign_scouts(
    session: FranchiseSession,
    *,
    entries: Optional[List[Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """One-click scouting: free scouts from finished files, then fill every open slot.

    Priority: your targets and watchlist, then the prospects around your projected
    picks, then the top of the board. Each prospect gets the scout who covers his
    region (the goalie scout takes goalies)."""
    state = _ensure_scouting_state(session)
    entries = list(entries if entries is not None else _draft_entries(session))
    if not entries:
        return {"ok": False, "message": "No draft class to scout yet.", "assigned": 0, "freed": 0}
    _sync_scouting_class(session, state, entries)
    cur = int(getattr(session, "calendar_cursor", 0) or 0)
    by_key = {str(e.get("key") or ""): e for e in entries if e.get("key")}

    freed = 0
    load: Dict[str, int] = {}
    for pid, ov in list((state.get("prospects") or {}).items()):
        if not isinstance(ov, dict):
            continue
        scout = str(ov.get("assigned_scout") or "").strip()
        if not scout:
            continue
        pct_done = float(ov.get("scouted_percentage") or 0.0)
        _rk = int((by_key.get(pid) or {}).get("rank") or 999)
        auto_done = bool(ov.get("auto_assigned")) and pct_done >= _auto_cap_for_rank(_rk, pid) and not ov.get("target") and not ov.get("watchlist")
        if pct_done >= 100.0 or auto_done or pid not in by_key:
            _set_prospect_overlay(state, pid, {"assigned_scout": "", "assigned_at_cursor": None})
            freed += 1
            continue
        sc = _scout_lookup(session, scout)
        sid = str((sc or {}).get("id") or scout)
        load[sid] = load.get(sid, 0) + 1

    limit = _assignment_slot_limit(state)
    used = _count_assigned_prospects(state)
    watch = {str(x) for x in (state.get("watchlist") or [])}
    pick = _projected_pick(session)
    in_range = set(_draft_range_keys(entries, pick, max(1, len(getattr(session, "team_by_id", {}) or {}) or 32)))

    def _prio(e: Mapping[str, Any]) -> Tuple[int, int]:
        k = str(e.get("key") or "")
        ov = _prospect_overlay(state, k)
        tier = 0 if (ov.get("target") or ov.get("watchlist") or k in watch) else 1 if k in in_range else 2
        # Next: anyone in the seven rounds with no OVR read yet comes before deeper work.
        if tier == 2 and float(ov.get("scouted_percentage") or 0.0) >= DRAFT_OVR_REVEAL_THRESHOLD:
            tier = 3
        return (tier, int(e.get("rank") or 999))

    assigned = 0
    for e in sorted(entries, key=_prio):
        if used >= limit:
            break
        k = str(e.get("key") or "")
        ov = _prospect_overlay(state, k)
        if str(ov.get("assigned_scout") or "").strip():
            continue
        if float(ov.get("scouted_percentage") or 0.0) >= 100.0:
            continue
        if ov.get("auto_assigned") is not False and float(ov.get("scouted_percentage") or 0.0) >= _auto_cap_for_rank(int(e.get("rank") or 999), k):
            continue
        if _prio(e)[0] >= 2 and int(e.get("rank") or 999) > AUTO_ASSIGN_MAX_RANK:
            continue
        sc = _best_scout_for(session, e, load)
        sid = str(sc.get("id") or "")
        current = float(ov.get("scouted_percentage") or 0.0)
        _set_prospect_overlay(state, k, {
            "assigned_scout": sid,
            "auto_assigned": True,
            "assigned_at_cursor": cur,
            "scouted_percentage": round(min(100.0, current + PASSIVE_ASSIGN_KICKSTART), 1),
        })
        load[sid] = load.get(sid, 0) + 1
        used += 1
        assigned += 1

    session._cached_scouting_prospects_payload = None
    session._cached_scouting_world_payload = None
    invalidate_session_payload_caches(session, "scouting_meta")
    msg = f"Staff assigned to {assigned} new file(s)"
    if freed:
        msg += f"; {freed} scout(s) moved off finished files"
    return {"ok": True, "message": msg + ".", "assigned": assigned, "freed": freed}


BULK_RANGE_MAX = 64


def bulk_scout_range(
    session: FranchiseSession,
    rank_from: int,
    rank_to: int,
    *,
    bump_auto: bool = True,
) -> Dict[str, Any]:
    """Bulk scouting: put scouts on every prospect ranked #rank_from..#rank_to.

    Uses the same daily-growth assignment as one-by-one scouting, inside the same slot
    limit. Finished files are freed first; with bump_auto, staff auto-picks outside the
    range give up their slots (furthest down the board first). Your own manual
    assignments are never bumped. Bulk files are manual, so they run to 100%.
    """
    state = _ensure_scouting_state(session)
    entries = list(_draft_entries(session))
    if not entries:
        return {"ok": False, "message": "No draft class to scout yet."}
    lo, hi = sorted((max(1, int(rank_from or 1)), max(1, int(rank_to or 1))))
    if hi - lo + 1 > BULK_RANGE_MAX:
        hi = lo + BULK_RANGE_MAX - 1
    _sync_scouting_class(session, state, entries)
    cur = int(getattr(session, "calendar_cursor", 0) or 0)
    by_key = {str(e.get("key") or ""): e for e in entries if e.get("key")}

    def _rank(e: Mapping[str, Any]) -> int:
        try:
            return int(e.get("rank") or 999)
        except (TypeError, ValueError):
            return 999

    targets = sorted((e for e in entries if lo <= _rank(e) <= hi), key=_rank)
    if not targets:
        return {"ok": False, "message": f"No prospects ranked #{lo}–#{hi}."}
    target_keys = {str(e.get("key") or "") for e in targets}

    freed = 0
    load: Dict[str, int] = {}
    for pid, ov in list((state.get("prospects") or {}).items()):
        if not isinstance(ov, dict) or not str(ov.get("assigned_scout") or "").strip():
            continue
        if float(ov.get("scouted_percentage") or 0.0) >= 100.0 or pid not in by_key:
            _set_prospect_overlay(state, pid, {"assigned_scout": "", "assigned_at_cursor": None})
            freed += 1
            continue
        sc = _scout_lookup(session, str(ov.get("assigned_scout")))
        sid = str((sc or {}).get("id") or ov.get("assigned_scout"))
        load[sid] = load.get(sid, 0) + 1

    already = full = 0
    need: List[Mapping[str, Any]] = []
    for e in targets:
        ov = _prospect_overlay(state, str(e.get("key") or ""))
        if float(ov.get("scouted_percentage") or 0.0) >= 100.0:
            full += 1
        elif str(ov.get("assigned_scout") or "").strip():
            already += 1
            if ov.get("auto_assigned"):
                # Promote staff auto-files in range to manual so they finish.
                _set_prospect_overlay(state, str(e.get("key") or ""), {"auto_assigned": False})
        else:
            need.append(e)

    limit = _assignment_slot_limit(state)
    used = _count_assigned_prospects(state)
    bumped = 0
    if bump_auto and used + len(need) > limit:
        bumpable = []
        for pid, ov in (state.get("prospects") or {}).items():
            if not isinstance(ov, dict) or pid in target_keys:
                continue
            if str(ov.get("assigned_scout") or "").strip() and ov.get("auto_assigned") and not ov.get("target") and not ov.get("watchlist"):
                bumpable.append((_rank(by_key.get(pid) or {}), pid))
        for _r, pid in sorted(bumpable, reverse=True):
            if used + len(need) <= limit:
                break
            ov = _prospect_overlay(state, pid)
            sid = str(ov.get("assigned_scout") or "")
            _set_prospect_overlay(state, pid, {"assigned_scout": "", "assigned_at_cursor": None})
            if sid in load:
                load[sid] = max(0, load[sid] - 1)
            used -= 1
            bumped += 1

    assigned = 0
    for e in need:
        if used >= limit:
            break
        k = str(e.get("key") or "")
        ov = _prospect_overlay(state, k)
        sc = _best_scout_for(session, e, load)
        sid = str(sc.get("id") or "")
        current = float(ov.get("scouted_percentage") or 0.0)
        _set_prospect_overlay(state, k, {
            "assigned_scout": sid,
            "auto_assigned": False,
            "assigned_at_cursor": cur,
            "scouted_percentage": round(min(100.0, current + PASSIVE_ASSIGN_KICKSTART), 1),
        })
        load[sid] = load.get(sid, 0) + 1
        used += 1
        assigned += 1
    no_room = len(need) - assigned

    session._cached_scouting_prospects_payload = None
    session._cached_scouting_world_payload = None
    invalidate_session_payload_caches(session, "scouting_meta")
    parts = [f"Scouts on {assigned} new file{'s' if assigned != 1 else ''} (#{lo}–#{hi})"]
    if already:
        parts.append(f"{already} already being scouted")
    if full:
        parts.append(f"{full} already full")
    if bumped:
        parts.append(f"{bumped} staff auto-pick{'s' if bumped != 1 else ''} moved off to make room")
    if no_room:
        parts.append(f"{no_room} didn't fit — all {limit} slots in use")
    msg = "; ".join(parts) + "."
    if assigned:
        _log_scouting(session, state, "assign", f"Bulk scouting #{lo}–#{hi}: {assigned} new file{'s' if assigned != 1 else ''}", count=assigned)
    return {
        "ok": bool(assigned or already or full),
        "message": msg,
        "assigned": assigned,
        "already": already,
        "full": full,
        "bumped": bumped,
        "no_room": no_room,
        "freed": freed,
        "range": [lo, hi],
    }


def set_auto_manage(session: FranchiseSession, enabled: bool) -> Dict[str, Any]:
    state = _ensure_scouting_state(session)
    state["auto_manage"] = bool(enabled)
    state["auto_manage_week"] = None
    out: Dict[str, Any] = {"ok": True, "auto_manage": bool(enabled)}
    if enabled:
        res = auto_assign_scouts(session)
        out.update({k: v for k, v in res.items() if k != "ok"})
        out["message"] = "Your staff will manage scout assignments every week. " + str(res.get("message") or "")
    else:
        out["message"] = "You're managing scout assignments yourself."
    return out


def _scouting_rng(session: FranchiseSession, *parts: Any) -> float:
    seed = hashlib.md5(
        f"{session.session_id}:scout:{':'.join(str(p) for p in parts)}".encode()
    ).hexdigest()
    return int(seed[:8], 16) / 0xFFFFFFFF


def _league_code_bucket(entry: Mapping[str, Any]) -> str:
    code = str(entry.get("league_code") or entry.get("league") or "").upper()
    if "NCAA" in code:
        return "NCAA"
    if code.startswith("EU_") or code in ("SHL", "LIIGA", "KHL"):
        return "Europe"
    if code.startswith("CHL") or code in ("OHL", "WHL", "QMJHL", "USHL"):
        return "CHL"
    return "CHL"


CPU_SCOUT_WORST = 36.0
CPU_SCOUT_BEST = 97.0


def ensure_team_scouting_profiles(session: FranchiseSession) -> Dict[str, Dict[str, Any]]:
    """Deterministic per-team scouting departments for CPU draft boards."""
    state = _ensure_scouting_state(session)
    existing = state.get("team_profiles")
    stamp = f"v2:{int(getattr(session, 'season_calendar_year', 0) or 0)}"
    if isinstance(existing, dict) and len(existing) >= len(session.team_ids or []) and state.get("team_profiles_stamp") == stamp:
        return existing

    profiles: Dict[str, Dict[str, Any]] = {}
    regions = ["North America", "Europe", "Scandinavia", "Russia / CIS", "Goaltending"]
    league_opts = ["CHL", "NCAA", "Europe"]

    # Departments are ranked first and graded second, so every league has a couple of
    # elite staffs, a couple of awful ones and everything between (they all used to land
    # within a few points of each other). Clubs keep most of their standing year to year.
    year = int(getattr(session, "season_calendar_year", 0) or 0)

    def _standing(tid: Any) -> float:
        dev = float(getattr(session.team_by_id.get(str(tid)), "development_quality", 0.5) or 0.5)
        return 0.62 * _scouting_rng(session, "dept", tid) + 0.20 * dev + 0.18 * _scouting_rng(session, "dept", tid, year)

    order = sorted((session.team_ids or []), key=_standing)
    spot = {str(tid): i / max(1, len(order) - 1) for i, tid in enumerate(order)}
    uid = str(getattr(session, "user_team_id", "") or "")

    for tid in session.team_ids or []:
        team = session.team_by_id.get(str(tid))
        risk = float(getattr(team, "risk_tolerance", 0.5) or 0.5)
        archetype = str(getattr(team, "archetype", "") or "").lower()
        seed = _scouting_rng(session, "profile", tid)

        scouting_quality = round(CPU_SCOUT_WORST + (CPU_SCOUT_BEST - CPU_SCOUT_WORST) * spot[str(tid)] ** 0.85, 1)
        if str(tid) == uid:
            scouting_quality = _own_department_quality(session)
        # Everything below used the club's development grade; it now follows the scouts.
        dev_q = max(0.0, min(1.0, (scouting_quality - CPU_SCOUT_WORST) / (CPU_SCOUT_BEST - CPU_SCOUT_WORST)))
        budget = int(1_200_000 + dev_q * 3_000_000 + seed * 500_000)
        n_scouts = 3 + int(dev_q * 6) + int(seed * 3)

        reg_strength = regions[int(seed * 5) % len(regions)]
        reg_weak = regions[int((1.0 - seed) * 5) % len(regions)]
        league_bias = league_opts[int(seed * 3) % len(league_opts)]

        # Knowing you are bad at this is its own skill: trust in the public list is mostly
        # independent of quality, so some poor staffs back their own bad reads.
        public_trust = round(0.38 + _scouting_rng(session, "trust", tid) * 0.28 + (1.0 - dev_q) * 0.05, 2)
        internal_trust = round(0.45 + dev_q * 0.35, 2)
        interview_trust = round(0.4 + dev_q * 0.3 + (seed - 0.5) * 0.1, 2)
        combine_trust = round(0.35 + dev_q * 0.4, 2)

        if "analytics" in archetype:
            public_trust = min(0.85, public_trust + 0.15)
            league_bias = "NCAA"
        if "old" in archetype or "traditional" in archetype:
            internal_trust = min(0.9, internal_trust + 0.12)
            league_bias = "CHL"

        profiles[str(tid)] = {
            "team_id": str(tid),
            "scouting_quality": scouting_quality,
            "amateur_scouting_budget": budget,
            "number_of_scouts": n_scouts,
            "regional_strengths": [reg_strength],
            "regional_weaknesses": [reg_weak],
            "league_biases": [league_bias],
            "public_board_trust": public_trust,
            "internal_board_trust": internal_trust,
            "interview_trust": interview_trust,
            "combine_trust": combine_trust,
            "risk_tolerance": round(risk, 2),
            "sleeper_detection": round(0.3 + dev_q * 0.45 + seed * 0.2, 2),
            "red_flag_detection": round(0.25 + dev_q * 0.5 + (1.0 - risk) * 0.15, 2),
            "goalie_scouting_quality": round(scouting_quality * (0.85 + seed * 0.2), 1),
            "defenseman_scouting_quality": round(scouting_quality * (0.9 + (1.0 - seed) * 0.15), 1),
            "forward_scouting_quality": round(scouting_quality * (0.95 + seed * 0.1), 1),
            "European_scouting_quality": round(scouting_quality * (0.7 + seed * 0.35), 1),
            "CHL_scouting_quality": round(scouting_quality * (0.85 + (1.0 - seed) * 0.2), 1),
            "NCAA_scouting_quality": round(scouting_quality * (0.75 + seed * 0.3), 1),
            "GM_scout_alignment": round(0.45 + dev_q * 0.35, 2),
            "GM_scout_disagreement_chance": round(0.08 + risk * 0.22, 2),
            "off_board_tendency": round(0.1 + risk * 0.35 + (1.0 - public_trust) * 0.2, 2),
            "do_not_draft_strictness": round(0.35 + (1.0 - risk) * 0.4, 2),
        }

    state["team_profiles"] = profiles
    state["team_profiles_stamp"] = stamp
    session.scouting_state = state
    return profiles


def get_team_scouting_profile(session: FranchiseSession, team_id: str) -> Dict[str, Any]:
    profiles = ensure_team_scouting_profiles(session)
    return dict(profiles.get(str(team_id)) or {})


def get_team_prospect_impression(
    session: FranchiseSession,
    team_id: str,
    prospect_id: str,
) -> Dict[str, Any]:
    state = _ensure_scouting_state(session)
    impressions = state.get("team_impressions") if isinstance(state.get("team_impressions"), dict) else {}
    team_row = impressions.get(str(team_id)) if isinstance(impressions.get(str(team_id)), dict) else {}
    return dict(team_row.get(str(prospect_id)) or {})


def _combine_label(score: float) -> str:
    if score >= 82:
        return "Elite"
    if score >= 72:
        return "Strong"
    if score >= 62:
        return "Average"
    if score >= 50:
        return "Below Average"
    return "Poor"


def _generate_combine_prospect_results(
    session: FranchiseSession,
    entry: Mapping[str, Any],
) -> Dict[str, Any]:
    pid = str(entry.get("key") or "")
    true_skating = float(entry.get("skating") or entry.get("true_ovr") or 70)
    true_strength = float(entry.get("physical") or entry.get("true_ovr") or 68)
    true_agility = float(entry.get("compete") or entry.get("true_ovr") or 70)
    true_endurance = float(entry.get("consistency") or entry.get("true_ovr") or 68)
    noise = (_scouting_rng(session, "combine", pid, "phys") - 0.5) * 14.0

    skating = max(35, min(99, true_skating + noise))
    strength = max(35, min(99, true_strength + (_scouting_rng(session, pid, "str") - 0.5) * 12))
    agility = max(35, min(99, true_agility + (_scouting_rng(session, pid, "agi") - 0.5) * 12))
    endurance = max(35, min(99, true_endurance + (_scouting_rng(session, pid, "end") - 0.5) * 10))
    combine_score = round((skating + strength + agility + endurance) / 4.0, 1)

    med_roll = _scouting_rng(session, pid, "med")
    medical_flag = med_roll < 0.12 or bool(entry.get("injury_history"))
    medical_risk = "High" if med_roll < 0.05 else "Moderate" if medical_flag else "Low"

    char_roll = _scouting_rng(session, pid, "char")
    interview_score = round(50 + char_roll * 40 + (float(entry.get("coachability") or 70) - 70) * 0.3, 1)
    if entry.get("character_concerns"):
        interview_score = max(35, interview_score - 18)

    stock_delta = 0
    if combine_score >= 78:
        stock_delta = 3 + int(_scouting_rng(session, pid, "rise") * 4)
    elif combine_score <= 52:
        stock_delta = -2 - int(_scouting_rng(session, pid, "fall") * 4)
    if medical_flag and medical_risk == "High":
        stock_delta -= 4

    return {
        "prospect_id": pid,
        "combine_invited": True,
        "combine_attended": True,
        "combine_score": combine_score,
        "skating_test_score": round(skating, 1),
        "strength_test_score": round(strength, 1),
        "agility_test_score": round(agility, 1),
        "endurance_score": round(endurance, 1),
        "medical_flag": medical_flag,
        "medical_risk_level": medical_risk,
        "interview_score": interview_score,
        "interview_summary": (
            "Strong leadership and compete level in team interviews."
            if interview_score >= 72
            else "Some questions about consistency and compete."
            if interview_score < 55
            else "Solid interview — no major red flags."
        ),
        "combine_stock_delta": stock_delta,
        "combine_stock_reason": (
            "Elite testing numbers"
            if stock_delta >= 3
            else "Medical concern surfaced"
            if medical_flag and stock_delta < 0
            else "Underwhelming athletic testing"
            if stock_delta <= -2
            else "Met expectations"
        ),
    }


def _generate_team_impression(
    session: FranchiseSession,
    team_id: str,
    entry: Mapping[str, Any],
    combine: Mapping[str, Any],
    profile: Mapping[str, Any],
) -> Dict[str, Any]:
    pid = str(entry.get("key") or "")
    pub_rank = int(entry.get("rank") or 999)
    league = _league_code_bucket(entry)
    region = str(entry.get("region") or "North America")
    pos = str(entry.get("position") or "").upper()

    iq_noise = (_scouting_rng(session, team_id, pid, "iq") - 0.5) * 2.0
    quality = float(profile.get("scouting_quality") or 60) / 100.0
    league_fit = 1.0
    if league in (profile.get("league_biases") or []):
        league_fit = 1.12
    elif league == "Europe" and float(profile.get("European_scouting_quality") or 60) < 62:
        league_fit = 0.88

    region_fit = 1.0
    if region in (profile.get("regional_strengths") or []):
        region_fit = 1.1
    elif region in (profile.get("regional_weaknesses") or []):
        region_fit = 0.85

    interview_imp = float(combine.get("interview_score") or 60)
    interview_imp += (iq_noise + (quality - 0.5) * 8) * float(profile.get("interview_trust") or 0.5)
    combine_imp = float(combine.get("combine_score") or 60) * float(profile.get("combine_trust") or 0.5)
    medical_imp = -12.0 if combine.get("medical_flag") and combine.get("medical_risk_level") == "High" else (
        -4.0 if combine.get("medical_flag") else 0.0
    )
    if float(profile.get("red_flag_detection") or 0.5) > 0.65 and combine.get("medical_flag"):
        medical_imp -= 4.0

    board_delta = (interview_imp - 60) * 0.08 + (combine_imp - 60) * 0.06 + medical_imp * 0.5
    board_delta *= league_fit * region_fit
    if pos == "G":
        gq = float(profile.get("goalie_scouting_quality") or 60)
        board_delta += (gq - 65) * 0.05

    risk_delta = medical_imp * 0.3
    if entry.get("character_concerns") and float(profile.get("do_not_draft_strictness") or 0.5) > 0.55:
        risk_delta -= 6.0
        board_delta -= 3.0

    confidence_delta = round((quality - 0.45) * 6 + league_fit * 2, 2)
    do_not_draft = False
    if combine.get("medical_risk_level") == "High" and float(profile.get("do_not_draft_strictness") or 0) > 0.7:
        do_not_draft = True
    if entry.get("character_concerns") and float(profile.get("risk_tolerance") or 0.5) < 0.35:
        do_not_draft = True

    scout_favorite = False
    sleeper_tag = False
    concern_tag = False
    if board_delta >= 4.0 and _scouting_rng(session, team_id, pid, "fav") < float(profile.get("off_board_tendency") or 0.2) + 0.15:
        scout_favorite = True
    if pub_rank > 45 and board_delta >= 5.0 and float(profile.get("sleeper_detection") or 0) > 0.55:
        sleeper_tag = True
    if board_delta <= -5.0 or do_not_draft:
        concern_tag = True

    scout_note = ""
    gm_note = ""
    if scout_favorite:
        scout_note = "Regional scout pushing hard — strong internal conviction."
    elif sleeper_tag:
        scout_note = "Late-round sleeper with tools that translate."
    elif concern_tag:
        scout_note = "Internal concern — recommend passing unless value extreme."
    if float(profile.get("GM_scout_disagreement_chance") or 0) > 0.25 and _scouting_rng(session, team_id, pid, "gm") < 0.3:
        gm_note = "GM prefers safer floor over scout's upside case."
        board_delta -= 2.0

    return {
        "team_id": str(team_id),
        "prospect_id": pid,
        "interview_impression": _combine_label(interview_imp),
        "combine_impression": _combine_label(combine_imp),
        "medical_impression": str(combine.get("medical_risk_level") or "Low"),
        "private_meeting_impression": "Not held",
        "scout_note": scout_note,
        "gm_note": gm_note,
        "board_delta": round(board_delta, 2),
        "risk_delta": round(risk_delta, 2),
        "confidence_delta": confidence_delta,
        "do_not_draft": do_not_draft,
        "scout_favorite": scout_favorite,
        "sleeper_tag": sleeper_tag,
        "concern_tag": concern_tag,
    }


def _select_combine_invites(session: FranchiseSession, entries: List[Dict[str, Any]]) -> List[str]:
    if not entries:
        return []
    invited: set = set()
    ranked = sorted(entries, key=lambda e: int(e.get("rank") or 999))

    for e in ranked[:40]:
        invited.add(str(e.get("key")))

    for e in ranked[34:58]:
        if _scouting_rng(session, "invite", e.get("key")) < 0.45:
            invited.add(str(e.get("key")))

    for e in entries:
        if str(e.get("risk") or "") == "High" and int(e.get("rank") or 999) <= 80:
            invited.add(str(e.get("key")))
        if int(e.get("stock_delta") or 0) >= 4:
            invited.add(str(e.get("key")))
        if float(e.get("scouting_confidence") or 50) < 50 and int(e.get("rank") or 999) <= 100:
            if _scouting_rng(session, "unc", e.get("key")) < 0.35:
                invited.add(str(e.get("key")))

    goalies = [e for e in entries if str(e.get("position") or "").upper() == "G"]
    goalies.sort(key=lambda e: int(e.get("rank") or 999))
    for e in goalies[:8]:
        invited.add(str(e.get("key")))

    cap = 75 if len(entries) > 120 else min(90, max(55, len(entries) // 2))
    if len(invited) > cap:
        ordered = sorted(invited, key=lambda pid: next(
            (int(e.get("rank") or 999) for e in entries if str(e.get("key")) == pid), 999
        ))
        invited = set(ordered[:cap])
    return sorted(invited, key=lambda pid: next(
        (int(e.get("rank") or 999) for e in entries if str(e.get("key")) == pid), 999
    ))


def _apply_public_combine_adjustments(
    session: FranchiseSession,
    entries: List[Dict[str, Any]],
    combine_map: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    from services.franchise_entry_draft import append_stock_history_snapshot

    adjusted = []
    for e in entries:
        row = dict(e)
        pid = str(row.get("key") or "")
        comb = combine_map.get(pid) or {}
        if not comb.get("combine_invited"):
            adjusted.append(row)
            continue
        delta = int(comb.get("combine_stock_delta") or 0)
        if delta:
            old_rank = int(row.get("rank") or 0)
            new_rank = max(1, old_rank - delta)
            row["rank"] = new_rank
            row["combine_stock_delta"] = delta
            row["combine_stock_reason"] = comb.get("combine_stock_reason")
            row["stock_reason"] = comb.get("combine_stock_reason") or row.get("stock_reason")
            if delta > 0:
                row["stock_label"] = "Riser"
            elif delta < 0:
                row["stock_label"] = "Faller"
            append_stock_history_snapshot(
                session, row, event_source="combine", date_label="Combine"
            )
        adjusted.append(row)

    adjusted.sort(key=lambda x: int(x.get("rank") or 999))
    for i, row in enumerate(adjusted, start=1):
        row["rank"] = i
    try:
        from services import draft_combine_engine as CE

        CE.annotate_rank_movement(
            {str(e.get("key") or ""): int(e.get("rank") or 0) for e in entries
             if (combine_map.get(str(e.get("key") or "")) or {}).get("combine_invited")},
            adjusted,
        )
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return adjusted


def _apply_attribute_combine(
    session: FranchiseSession,
    entries: List[Dict[str, Any]],
    invite_ids: List[str],
    combine_results: Dict[str, Dict[str, Any]],
) -> None:
    from services import draft_combine_engine as CE

    draft_year = int(getattr(session, "season_calendar_year", 0) or 0) + 1
    salt = str(getattr(session, "session_id", "") or "combine")
    players = CE.build_prospect_player_index(session)
    invite_set = set(invite_ids)
    invitees = [e for e in entries if str(e.get("key") or "") in invite_set]
    tested = CE.run_combine_testing(salt, draft_year, invitees, players)
    truth = CE.interview_truth(invitees, players)
    for e in invitees:
        pid = str(e.get("key") or "")
        res = tested.get(pid)
        if not res:
            continue
        row = combine_results.setdefault(pid, {"prospect_id": pid})
        goalie = str(e.get("position") or "").upper().startswith("G")
        cz = float((truth.get(pid) or {}).get("total_z") or 0.0)
        boost, reason = CE.public_stock_boost(res, cz, goalie=goalie)
        med = dict(res.get("medical") or {})
        row.update({
            "combine_invited": True,
            "combine_attended": True,
            "tested": bool(res.get("tested")),
            "measurements": res.get("measurements") or {},
            "tests": res.get("tests") or {},
            "combine_score": res.get("combine_score") if res.get("combine_score") is not None else row.get("combine_score"),
            "combine_label": res.get("combine_label"),
            "athletic_pct": res.get("athletic_pct"),
            "athletic_rank": res.get("athletic_rank"),
            "tested_count": res.get("tested_count"),
            "medical": med,
            "medical_flag": med.get("level") in ("Moderate", "High"),
            "medical_risk_level": med.get("level") or "Low",
            "interview_score": round(_clamp_score(60.0 + 12.0 * cz), 1),
            "interview_red_flags": list((truth.get(pid) or {}).get("red_flags") or []),
            "combine_stock_delta": int(round(boost)),
            "combine_stock_boost": boost,
            "combine_stock_reason": reason,
            "combine_stock_test": CE.stock_driver_test(res, boost),
        })
        # Skating/strength/agility/endurance summaries now come from real tests.
        tests = res.get("tests") or {}

        def _pct(*ids: str) -> Optional[float]:
            vals = [float((tests.get(i) or {}).get("pct")) for i in ids if (tests.get(i) or {}).get("pct") is not None]
            return round(40 + 0.55 * sum(vals) / len(vals), 1) if vals else None

        for field, ids in (("skating_test_score", ("pro_agility", "standing_long_jump")), ("strength_test_score", ("bench_press", "grip_strength", "wingate_peak")),
                           ("agility_test_score", ("pro_agility", "y_balance")), ("endurance_score", ("vo2_max", "wingate_fatigue"))):
            v = _pct(*ids)
            if v is not None:
                row[field] = v
        try:
            p = players.get(pid)
            if p is not None:
                setattr(p, "draft_combine", CE.public_block({**res, "draft_year": draft_year}, consensus={"score": row["interview_score"], "label": CE.interview_label(cz), "grade": CE.interview_grade(cz)}, stock={"delta": row["combine_stock_delta"], "reason": reason}))
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    session.draft_combine_catalog = CE.test_catalog()


def _clamp_score(v: float) -> float:
    return max(30.0, min(95.0, float(v)))


def run_franchise_draft_combine(session: FranchiseSession) -> Dict[str, Any]:
    """Run combine once per offseason — invites, testing, CPU impressions, final board prep."""
    if getattr(session, "draft_combine_done", False) and session.draft_combine_payload:
        return dict(session.draft_combine_payload)

    state = _ensure_scouting_state(session)
    profiles = ensure_team_scouting_profiles(session)
    board = get_cached_draft_class_rankings(session, session.sim)
    entries = list(board.get("entries") or [])
    invite_ids = _select_combine_invites(session, entries)
    invite_set = set(invite_ids)

    combine_results: Dict[str, Dict[str, Any]] = {}
    for e in entries:
        pid = str(e.get("key") or "")
        if pid not in invite_set:
            combine_results[pid] = {"prospect_id": pid, "combine_invited": False, "combine_attended": False}
            continue
        combine_results[pid] = _generate_combine_prospect_results(session, e)
    # Real testing: measurements + NHL combine tests driven by each prospect's own
    # attributes (services/draft_combine_engine). Replaces the old noise-on-OVR scores.
    try:
        _apply_attribute_combine(session, entries, invite_ids, combine_results)
    except Exception:
        import logging

        logging.getLogger(__name__).exception("attribute combine failed; legacy scores kept")

    team_impressions: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for tid in session.team_ids or []:
        team_impressions[str(tid)] = {}
        profile = profiles.get(str(tid)) or {}
        for pid in invite_ids:
            entry = next((x for x in entries if str(x.get("key")) == pid), {})
            team_impressions[str(tid)][pid] = _generate_team_impression(
                session, str(tid), entry, combine_results.get(pid) or {}, profile
            )

    adjusted_entries = _apply_public_combine_adjustments(session, entries, combine_results)
    state["team_impressions"] = team_impressions
    state["combine_results"] = combine_results
    session.scouting_state = state

    invited_rows = []
    for pid in invite_ids:
        entry = next((x for x in adjusted_entries if str(x.get("key")) == pid), {})
        comb = combine_results.get(pid) or {}
        uid = str(session.user_team_id)
        user_imp = (team_impressions.get(uid) or {}).get(pid) or {}
        user_overlay = _prospect_overlay(state, pid)
        scouted = float(user_overlay.get("scouted_percentage") or entry.get("scouting_confidence") or 40)
        row = {**entry, **comb, **user_imp}
        if scouted < 55:
            for field in (
                "skating_test_score", "strength_test_score", "agility_test_score",
                "endurance_score", "interview_score",
            ):
                if field in row and row[field] is not None:
                    val = float(row[field])
                    row[field] = f"{_combine_label(val)} range"
            row["combine_score"] = _combine_label(float(comb.get("combine_score") or 60))
        row["final_board_delta"] = user_imp.get("board_delta")
        row["scout_favorite"] = user_imp.get("scout_favorite") or user_overlay.get("target")
        row["do_not_draft"] = user_imp.get("do_not_draft") or user_overlay.get("do_not_draft")
        invited_rows.append(row)

    top_testers = sorted(
        [combine_results[p] for p in invite_ids if combine_results.get(p, {}).get("combine_score")],
        key=lambda x: -float(x.get("combine_score") or 0),
    )[:8]
    medical_concerns = [
        combine_results[p] for p in invite_ids
        if combine_results.get(p, {}).get("medical_flag")
    ][:8]
    best_interviews = sorted(
        [combine_results[p] for p in invite_ids],
        key=lambda x: -float(x.get("interview_score") or 0),
    )[:6]
    worst_interviews = sorted(
        [combine_results[p] for p in invite_ids if float(combine_results[p].get("interview_score") or 100) < 55],
        key=lambda x: float(x.get("interview_score") or 0),
    )[:4]
    def _move(r: Dict[str, Any]) -> int:
        return int(r.get("combine_rank_change") if r.get("combine_rank_change") is not None else r.get("combine_stock_delta") or 0)

    risers = sorted([r for r in invited_rows if _move(r) >= 2], key=lambda r: -_move(r))[:8]
    fallers = sorted([r for r in invited_rows if _move(r) <= -2], key=_move)[:8]

    meeting_options = []
    for pid in invite_ids[:12]:
        entry = next((x for x in adjusted_entries if str(x.get("key")) == pid), {})
        meeting_options.append({
            "prospect_id": pid,
            "name": entry.get("name"),
            "position": entry.get("position"),
            "rank": entry.get("rank"),
            "already_met": bool(
                _prospect_overlay(state, pid).get("dinner_status", "").lower().startswith("complet")
            ),
        })

    payload = {
        "completed": True,
        "invite_count": len(invite_ids),
        "invited_prospect_ids": invite_ids,
        "prospects": invited_rows,
        "combine_results": combine_results,
        "top_testers": top_testers,
        "medical_concerns": medical_concerns,
        "best_interviews": best_interviews,
        "worst_interviews": worst_interviews,
        "late_risers": risers,
        "late_fallers": fallers,
        "meeting_options": meeting_options,
        "final_rankings": adjusted_entries[:60],
        "user_team_impressions": team_impressions.get(str(session.user_team_id)) or {},
        "draft_year": int(session.season_calendar_year) + 1,
        "test_catalog": list(getattr(session, "draft_combine_catalog", None) or []),
    }
    session.draft_combine_payload = payload
    session.draft_combine_done = True
    invalidate_session_payload_caches(session, "draft_combine")
    return payload


COMBINE_INTERVIEW_LIMIT = 20
COMBINE_DINNER_LIMIT = 4


def apply_combine_user_meeting(
    session: FranchiseSession,
    prospect_id: str,
    meeting_type: str,
) -> Dict[str, Any]:
    """User-team private interview or dinner during combine.

    O1/O2: limited (20 interviews, 4 dinners a year, one of each per prospect), only during
    or after the combine, and the outcome depends on who the kid actually is — a dinner
    with a character risk can go badly."""
    import random as _random

    if not getattr(session, "draft_combine_done", False):
        if str(getattr(session, "offseason_stage", "") or "") != "draft_combine":
            raise ValueError("The draft combine hasn't started yet.")
        run_franchise_draft_combine(session)

    mt = str(meeting_type or "").lower()
    if mt not in ("interview", "dinner"):
        raise ValueError("Meeting type must be 'interview' or 'dinner'.")
    state = _ensure_scouting_state(session)
    pid = str(prospect_id or "")
    known = {
        str(row.get("prospect_id") or row.get("key") or "")
        for row in ((getattr(session, "draft_combine_payload", None) or {}).get("prospects") or [])
        if isinstance(row, dict)
    }
    if known and pid not in known:
        raise ValueError("That prospect isn't at the combine.")
    uid = str(session.user_team_id)
    impressions = state.setdefault("team_impressions", {})
    team_row = impressions.setdefault(uid, {})
    imp = dict(team_row.get(pid) or get_team_prospect_impression(session, uid, pid))
    done_key = "dinner_held" if mt == "dinner" else "interview_held"
    if imp.get(done_key):
        raise ValueError(f"You already had a {mt} with him.")
    year = str(getattr(session, "season_calendar_year", 0) or 0)
    used_all = state.setdefault("combine_meetings_used", {})
    used = dict(used_all.get(year) or {})
    limit = COMBINE_DINNER_LIMIT if mt == "dinner" else COMBINE_INTERVIEW_LIMIT
    if int(used.get(mt, 0) or 0) >= limit:
        raise ValueError(f"You've used all {limit} {mt}s this year.")
    used[mt] = int(used.get(mt, 0) or 0) + 1
    used_all[year] = used

    z = float(imp.get("interview_z") or 0.0)
    flags = [str(f) for f in (imp.get("interview_flags") or [])]
    rng = _random.Random(f"combine_meet|{uid}|{pid}|{mt}|{year}")
    reveal = z + rng.gauss(0.0, 0.6) - (0.9 if "character" in flags else 0.0)
    scale = 4.5 if mt == "dinner" else 2.5
    bonus = round(scale * max(-1.0, min(1.0, reveal / 1.4)), 2)
    if reveal >= 0.9:
        label = "Excellent"
        summary = "Polished, self-aware and hungry — the room came away sold." if mt == "dinner" else "Sharp interview. He answered the hard questions straight."
    elif reveal >= 0.1:
        label = "Positive"
        summary = "Good kid, good answers. Nothing that changes the file much."
    elif reveal >= -0.7:
        label = "Mixed"
        summary = "Guarded. Some answers felt rehearsed and the staff isn't sure what they got."
    else:
        label = "Concerning"
        summary = "It went sideways — attitude questions the scouts now have to run down." if mt == "dinner" else "Rough interview. He bristled at the accountability questions."
    imp[done_key] = True
    imp["private_meeting_impression"] = label
    imp["board_delta"] = round(float(imp.get("board_delta") or 0) + bonus, 2)
    imp["confidence_delta"] = round(float(imp.get("confidence_delta") or 0) + (3.0 if mt == "dinner" else 2.0), 2)
    if mt == "dinner" and label == "Excellent":
        imp["scout_favorite"] = True
        imp["scout_note"] = "Private dinner — GM and scouts aligned on fit."
    elif label == "Concerning":
        imp["concern_tag"] = True
        imp["scout_note"] = "Private meeting raised red flags."
    imp["private_meeting_summary"] = summary
    team_row[pid] = imp
    state["team_impressions"] = impressions

    overlay_patch: Dict[str, Any] = {}
    if mt == "dinner":
        overlay_patch["dinner_status"] = "Completed"
        overlay_patch["target"] = True
    else:
        overlay_patch["interview_status"] = "Completed"
    _set_prospect_overlay(state, pid, overlay_patch)
    session.scouting_state = state

    if session.draft_combine_payload:
        payload = dict(session.draft_combine_payload)
        for row in payload.get("prospects") or []:
            if str(row.get("prospect_id") or row.get("key")) == pid:
                row.update(imp)
                row["private_meeting_summary"] = imp.get("private_meeting_summary")
        payload["user_team_impressions"] = impressions.get(uid) or {}
        session.draft_combine_payload = payload

    invalidate_session_payload_caches(session, "combine_meeting")
    return {
        "ok": True,
        "impression": imp,
        "draft_combine": session.draft_combine_payload,
    }


def get_draft_combine_payload(session: FranchiseSession) -> Dict[str, Any]:
    if getattr(session, "draft_combine_done", False) and session.draft_combine_payload:
        return dict(session.draft_combine_payload)
    return run_franchise_draft_combine(session)



def build_prospect_war_room(session: FranchiseSession, prospect_id: str, entries: Optional[List[Mapping[str, Any]]] = None) -> Dict[str, Any]:
    """Live dossier block: your file on him, who is on him, where he goes, how he ranks.

    Computed fresh on every profile request (cheap), so scouting changes show at once.
    """
    pid = str(prospect_id or "")
    state = _ensure_scouting_state(session)
    entries = list(entries if entries is not None else _draft_entries(session))
    entry = next((e for e in entries if str(e.get("key") or "") == pid), None) or {}
    overlay = _prospect_overlay(state, pid)
    ctx = _draft_franchise_date_context(session)
    month = ctx.get("month")
    cursor = int(getattr(session, "calendar_cursor", 0) or 0)

    # ── Your file ────────────────────────────────────────────────────────
    try:
        yours = float(_scouted_pct(entry, overlay, month)) if entry else 0.0
    except Exception:
        yours = float(overlay.get("scouted_percentage") or 0.0)
    try:
        public = float(entry.get("public_scouting_confidence") or entry.get("scouting_confidence") or 0.0)
    except (TypeError, ValueError):
        public = 0.0
    scouts = _scout_pool(session)
    by_id = {str(sc.get("id")): sc for sc in scouts}
    load: Dict[str, int] = {}
    for ov in (state.get("prospects") or {}).values():
        if isinstance(ov, dict) and str(ov.get("assigned_scout") or "").strip():
            k = str(ov.get("assigned_scout")).strip()
            load[k] = load.get(k, 0) + 1
    assigned_raw = str(overlay.get("assigned_scout") or "").strip()
    assigned = by_id.get(assigned_raw) or next((sc for sc in scouts if sc.get("name") == assigned_raw), None)
    days_assigned = None
    days_to_full = None
    if assigned_raw:
        at = overlay.get("assigned_at_cursor")
        if at is not None:
            days_assigned = max(0, cursor - int(at))
            days_to_full = max(0, PASSIVE_FULL_FILE_DAYS - days_assigned)
    recommended = None
    try:
        recommended = _best_scout_for(session, entry, dict(load)) if entry else None
    except Exception:
        recommended = None
    file_block = {
        "yours": round(yours, 1),
        "public": round(public, 1),
        "reveal_at": DRAFT_OVR_REVEAL_THRESHOLD,
        "exact_at": DRAFT_OVR_EXACT_THRESHOLD,
        "assigned_scout_id": str((assigned or {}).get("id") or assigned_raw or ""),
        "assigned_scout_name": str((assigned or {}).get("name") or assigned_raw or ""),
        "assigned_scout_region": str((assigned or {}).get("region") or ""),
        "days_assigned": days_assigned,
        "days_to_full_file": days_to_full,
        "watchlist": bool(overlay.get("watchlist")) or pid in [str(x) for x in (state.get("watchlist") or [])],
        "target": bool(overlay.get("target")),
        "do_not_draft": bool(overlay.get("do_not_draft")),
        "film_study_done": bool(overlay.get("film_study_complete")) or (bool((overlay.get("requested_reports") or {}).get("film_study")) if isinstance(overlay.get("requested_reports"), dict) else False),
        "interview_status": overlay.get("interview_status"),
        "medical_status": overlay.get("medical_status"),
        "notes": [str(n) for n in list(overlay.get("notes") or [])[-6:]],
        "evidence": [dict(x) for x in list(overlay.get("evidence") or [])[-18:] if isinstance(x, dict)],
        "red_flags": [str(n) for n in list(overlay.get("red_flags") or [])[-4:]],
        "recommended_scout_id": str((recommended or {}).get("id") or ""),
    }
    staff = [
        {
            "id": str(sc.get("id")),
            "name": str(sc.get("name")),
            "title": str(sc.get("title") or sc.get("role") or ""),
            "region": str(sc.get("region") or ""),
            "quality": int(sc.get("quality") or 0),
            "tier": str(sc.get("scout_tier") or ""),
            "load": int(load.get(str(sc.get("id")), 0)),
            "days_to_72": int(sc.get("speed_days_to_72") or 0),
            "recommended": str(sc.get("id")) == file_block["recommended_scout_id"],
            "personality": SCOUT_PERSONALITIES[_scout_personality(session, sc)]["label"],
            "personality_blurb": SCOUT_PERSONALITIES[_scout_personality(session, sc)]["blurb"],
            "hit_rate": _scout_track_record(session, sc)["hit_rate"],
            "years": _scout_track_record(session, sc)["years"],
        }
        for sc in scouts
    ]

    # ── Budget & action prices ───────────────────────────────────────────
    budget = float(state.get("budget") or DEFAULT_SCOUTING_BUDGET)
    used = float(state.get("used_budget") or 0.0)
    prices = {}
    for act in ("player_focus", "live_viewing", "film_study", "interview", "medical_review"):
        try:
            prices[act] = round(_estimate_cost({"intensity": "normal"}, act, state, n_targets=1))
        except Exception:
            continue

    # ── Draft range & who picks there ────────────────────────────────────
    try:
        rank = int(entry.get("rank") or entry.get("consensus_rank") or 0)
    except (TypeError, ValueError):
        rank = 0
    order: List[str] = []
    st = getattr(session, "standings", None)
    recs = getattr(st, "records", None) if st is not None else None
    if isinstance(recs, dict) and recs:
        rows = []
        for tid, rec in recs.items():
            try:
                pct = float(rec.point_pct()) if hasattr(rec, "point_pct") else 0.5
            except Exception:
                pct = 0.5
            rows.append((pct, str(tid)))
        rows.sort()
        order = [tid for _p, tid in rows]
    if not order:
        order = [str(getattr(t, "team_id", "")) for t in list(getattr(getattr(session.sim, "league", None), "teams", None) or [])]
    lo = max(1, rank - 3) if rank else None
    hi = (rank + 5) if rank else None
    teams_in_range = []
    if lo and order:
        for pick in range(lo, min(hi, len(order)) + 1):
            tid = order[pick - 1]
            team = (getattr(session, "team_by_id", {}) or {}).get(tid)
            teams_in_range.append({
                "pick": pick,
                "team_id": tid,
                "abbr": str(getattr(team, "abbreviation", None) or getattr(team, "abbr", None) or tid),
                "name": str(getattr(team, "name", None) or tid),
                "is_user": tid == str(getattr(session, "user_team_id", "")),
            })
    user_pick = _projected_pick(session)
    draft_range = {
        "rank": rank or None,
        "low": lo,
        "high": hi,
        "round": 1 if rank and rank <= 32 else (2 if rank and rank <= 64 else 3),
        "user_pick": user_pick,
        "user_in_range": bool(lo and hi and lo <= user_pick <= hi),
        "teams": teams_in_range[:9],
    }

    # ── How he ranks: league, position, class ───────────────────────────
    def _f(e, k):
        try:
            return float(e.get(k) or 0.0)
        except (TypeError, ValueError):
            return 0.0

    league = str(entry.get("league") or "")
    pos = str(entry.get("position") or "")
    pos_group = "G" if pos == "G" else ("D" if pos == "D" else "F")
    same_league = [e for e in entries if str(e.get("league") or "") == league]
    same_pos = [e for e in entries if (("G" if str(e.get("position")) == "G" else ("D" if str(e.get("position")) == "D" else "F")) == pos_group)]

    def _rank_in(pool, key):
        if not pool or not entry:
            return None
        ordered = sorted(pool, key=lambda e: _f(e, key), reverse=True)
        for i, e in enumerate(ordered):
            if str(e.get("key")) == pid:
                return {"rank": i + 1, "of": len(ordered)}
        return None

    ranks = {
        "league": league,
        "league_points": _rank_in(same_league, "points") if pos != "G" else None,
        "league_ppg": _rank_in([e for e in same_league if _f(e, "gp") >= 3], "ppg") if pos != "G" else None,
        "position_board": None,
        "class_war": _rank_in(entries, "war") if pos != "G" else None,
        "class_nhle": _rank_in(entries, "nhle") if pos != "G" else None,
    }
    if entry:
        ordered = sorted(same_pos, key=lambda e: int(e.get("rank") or 9999))
        for i, e in enumerate(ordered):
            if str(e.get("key")) == pid:
                ranks["position_board"] = {"rank": i + 1, "of": len(ordered), "group": pos_group}
                break

    def _int_or_none(v):
        try:
            return int(v) if v not in (None, "", "None") else None
        except (TypeError, ValueError):
            return None

    rank_path = [
        {"label": "Preseason", "rank": _int_or_none(entry.get("preseason_rank"))},
        {"label": "Midseason", "rank": _int_or_none(entry.get("midseason_rank"))},
        {"label": "Last week", "rank": _int_or_none(entry.get("rank_prev") or entry.get("previous_rank"))},
        {"label": "Now", "rank": rank or None},
    ]
    projected = {
        "gp": _int_or_none(entry.get("projected_gp")),
        "goals": _int_or_none(entry.get("projected_goals")),
        "assists": _int_or_none(entry.get("projected_assists")),
        "points": _int_or_none(entry.get("projected_points")),
    }
    context = {
        "production_context": entry.get("production_context"),
        "league_difficulty": entry.get("league_difficulty"),
        "scoring_environment": entry.get("scoring_environment"),
        "translation_risk": entry.get("translation_risk"),
        "quality_of_competition": entry.get("quality_of_competition"),
        "hometown": entry.get("hometown") or entry.get("birth_city"),
        "stock_label": entry.get("weekly_stock_label") or entry.get("stock_label"),
        "stock_reason": entry.get("weekly_stock_reason") or entry.get("stock_reason"),
        "scout_grade": entry.get("scout_grade"),
        "talent_grade": entry.get("talent_grade") or entry.get("scout_tier"),
    }
    return {
        "file": file_block,
        "scouts": staff,
        "budget": {"total": round(budget), "used": round(used), "left": round(max(0.0, budget - used)), "prices": prices},
        "draft_range": draft_range,
        "ranks": ranks,
        "rank_path": rank_path,
        "projected_season": projected,
        "context": context,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Scout staff — personalities, track records, regional objectives, evidence
# ═══════════════════════════════════════════════════════════════════════════
# Each scout has a personality that changes what he is good at (and how he leans),
# a career record, and — instead of a hand-picked player list — an objective for his
# region. Objectives pull matching files forward every day and the scout files a
# report when he has seen enough. Every in-person or tape action now leaves typed
# evidence on the file, read through that scout's accuracy and lean.

SCOUT_PERSONALITIES: Dict[str, Dict[str, Any]] = {
    "tools": {
        "label": "Tools guy",
        "blurb": "Lives in the rink. His live viewings are the sharpest on staff; he shrugs at box scores.",
        "visit_noise": 0.6, "film_noise": 1.2, "talk_noise": 1.0, "lean": 0.0,
    },
    "numbers": {
        "label": "Numbers guy",
        "blurb": "Starts with league-adjusted scoring. Builds files faster on producers; reads tape well.",
        "visit_noise": 1.15, "film_noise": 0.75, "talk_noise": 1.1, "lean": 0.0, "producer_speed": 1.18,
    },
    "character": {
        "label": "Character hawk",
        "blurb": "Talks to billets, coaches and trainers. Interviews and dinners come back with real detail.",
        "visit_noise": 1.0, "film_noise": 1.15, "talk_noise": 0.55, "lean": 0.0,
    },
    "optimist": {
        "label": "Believer",
        "blurb": "Falls for upside. Finds the late bloomers, and grades everyone a touch high.",
        "visit_noise": 1.0, "film_noise": 1.0, "talk_noise": 1.0, "lean": 3.0, "sleeper_speed": 1.2,
    },
    "skeptic": {
        "label": "Skeptic",
        "blurb": "Hard grader. Rarely wrong on a bust, sometimes low on a star.",
        "visit_noise": 0.85, "film_noise": 0.85, "talk_noise": 0.9, "lean": -2.5,
    },
}

SCOUT_OBJECTIVES: Dict[str, Dict[str, Any]] = {
    "verify_top": {"label": "Verify the top of the board", "blurb": "Second and third looks at the region's first-round names."},
    "our_range": {"label": "Cover our pick range", "blurb": "Everyone projected around where we pick first."},
    "sleepers": {"label": "Dig for sleepers", "blurb": "Ranks 65–250. Finds the players the public board is low on."},
    "defense": {"label": "Find a defenceman", "blurb": "Top-160 defencemen in his region."},
    "goalie": {"label": "Find a goalie", "blurb": "Top-200 goalies. The goalie scout works every region."},
    "character": {"label": "Check the character risks", "blurb": "Top-200 names with character or translation flags."},
}

OBJECTIVE_DAILY = 1.15          # per file, before the scout's speed
OBJECTIVE_WORKLOAD = 4          # files a scout works at once under an objective
OBJECTIVE_FILE_CAP = 80.0       # objective work alone takes a file past the OVR reveal
# "Second looks" objectives keep going to a full file and report at the exact-OVR mark.
OBJECTIVE_DEEP = {"verify_top": (100.0, 92.0), "our_range": (100.0, 92.0)}


def _objective_cap(key: str) -> Tuple[float, float]:
    """(file cap, report threshold) for an objective."""
    return OBJECTIVE_DEEP.get(key, (OBJECTIVE_FILE_CAP, DRAFT_OVR_REVEAL_THRESHOLD))
OBJECTIVE_REPORTS_MAX = 40

_TRACK_FINDS = (
    "Pounded the table for a {r}-rounder who became a top-four defenceman.",
    "Had a {r}-round winger in his top 40. He's a 25-goal man now.",
    "Flagged a {r}-round goalie nobody else had seen. Started 50 games at 24.",
    "Talked the room off a trade-down and into a future captain.",
    "Found an overage centre in the {r} round who stuck as a third-line pivot.",
)
_TRACK_MISSES = (
    "Had a first-round winger who never played an NHL game.",
    "Was low on a {r}-round pick who became an All-Star elsewhere.",
    "Signed off on a medical that turned into three lost seasons.",
    "Pushed for a 'safe' defenceman who topped out in the AHL.",
    "Wrote off a small forward who scored 30 in the league two years later.",
)


# --------------------------------------------------------------------------- places
# A scout is pinned to one place. Price = flight (real distance) + a weekly bill (what it
# costs to live there x what the scout earns). Playing leagues, not passports, decide
# where a prospect is watched.
SCOUT_PLACES: Dict[str, Dict[str, Any]] = {
    "west-canada": {"label": "Western Canada", "region": "North America", "lat": 51.5, "lon": -111.0, "weekly": 8_000},
    "ontario": {"label": "Ontario", "region": "North America", "lat": 44.0, "lon": -80.0, "weekly": 7_500},
    "quebec": {"label": "Quebec & Maritimes", "region": "North America", "lat": 47.2, "lon": -69.0, "weekly": 7_500},
    "usa": {"label": "United States", "region": "North America", "lat": 42.5, "lon": -92.0, "weekly": 10_000},
    "sweden": {"label": "Sweden", "region": "Scandinavia", "lat": 60.0, "lon": 15.5, "weekly": 13_000},
    "finland": {"label": "Finland", "region": "Scandinavia", "lat": 62.0, "lon": 25.5, "weekly": 12_000},
    "central-europe": {"label": "Czechia & Slovakia", "region": "Europe", "lat": 49.4, "lon": 17.5, "weekly": 9_000},
    "alps": {"label": "Germany & Switzerland", "region": "Europe", "lat": 48.4, "lon": 9.5, "weekly": 14_000},
    "russia": {"label": "Russia", "region": "Russia / CIS", "lat": 55.8, "lon": 42.0, "weekly": 17_000},
}
FLIGHT_BASE = 1_500.0
FLIGHT_PER_KM = 6.0
POST_WORKLOAD = 8        # files a pinned scout builds at once
POST_DAILY = 1.35        # % per file per day, before his speed
POST_AREA_DAILY = 0.12   # everyone else playing there
POST_HERE_MULT = 1.25    # staff files are quicker when a scout is on site ...
POST_AWAY_MULT = 0.65    # ... and slower when it is all phone calls and video

POST_BRIEFS: Dict[str, str] = {
    "best": "The best players there",
    "our_range": "Players near our pick",
    "sleepers": "Late-round sleepers",
    "defense": "Defencemen",
    "goalie": "Goalies",
    "character": "Character risks",
}

_CLUB_COORDS: Dict[str, Tuple[float, float]] = {
    "anaheim": (33.8, -117.9), "utah": (40.8, -111.9), "salt lake": (40.8, -111.9), "arizona": (33.4, -112.0),
    "boston": (42.4, -71.1), "buffalo": (42.9, -78.9), "calgary": (51.0, -114.1), "carolina": (35.8, -78.7),
    "raleigh": (35.8, -78.7), "chicago": (41.9, -87.7), "colorado": (39.7, -105.0), "denver": (39.7, -105.0),
    "columbus": (40.0, -83.0), "dallas": (32.8, -96.8), "detroit": (42.3, -83.1), "edmonton": (53.5, -113.5),
    "florida": (26.2, -80.3), "sunrise": (26.2, -80.3), "los angeles": (34.0, -118.3), "minnesota": (44.9, -93.1),
    "montreal": (45.5, -73.6), "nashville": (36.2, -86.8), "new jersey": (40.7, -74.2), "newark": (40.7, -74.2),
    "new york": (40.7, -74.0), "ottawa": (45.3, -75.9), "philadelphia": (39.9, -75.2), "pittsburgh": (40.4, -80.0),
    "san jose": (37.3, -121.9), "seattle": (47.6, -122.4), "st. louis": (38.6, -90.2), "st louis": (38.6, -90.2),
    "tampa": (27.9, -82.5), "toronto": (43.6, -79.4), "vancouver": (49.3, -123.1), "vegas": (36.1, -115.2),
    "washington": (38.9, -77.0), "winnipeg": (49.9, -97.1), "quebec": (46.8, -71.2), "houston": (29.8, -95.4),
    "atlanta": (33.7, -84.4), "hartford": (41.8, -72.7),
}


def place_for(entry: Mapping[str, Any]) -> str:
    """Where you have to go to watch him: his league, then his country."""
    code = str(entry.get("league_code") or entry.get("league") or "").upper()
    for keys, place in (
        (("QMJHL", "LHJMQ", "MHL_MAR"), "quebec"),
        (("WHL", "BCHL", "AJHL", "SJHL", "MJHL"), "west-canada"),
        (("OHL", "OJHL"), "ontario"),
        (("USHL", "NCAA", "USNTDP", "NTDP", "NAHL", "USHS", "AHL"), "usa"),
        (("SHL", "J20", "ALLSVENSKAN", "NOR", "DEN"), "sweden"),
        (("LIIGA", "SM-S", "MESTIS"), "finland"),
        (("KHL", "MHL", "VHL"), "russia"),
        (("CZ", "SLOVAK", "_SK"), "central-europe"),
        (("DEL", "SWISS", "AUT", "NLA", "DNL"), "alps"),
    ):
        if any(k in code for k in keys):
            return place
    if code == "NL":
        return "alps"
    c = str(entry.get("country") or "").strip().lower()
    if c in ("united states", "usa", "us"):
        return "usa"
    if c in ("sweden", "norway", "denmark"):
        return "sweden"
    if c == "finland":
        return "finland"
    if c in ("russia", "belarus", "kazakhstan"):
        return "russia"
    if c in ("germany", "switzerland", "austria", "france", "italy"):
        return "alps"
    if c in ("canada", "", "unknown"):
        return "ontario"
    return "central-europe"


def _km(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    la1, lo1, la2, lo2 = (math.radians(x) for x in (a[0], a[1], b[0], b[1]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 6371.0 * 2.0 * math.asin(min(1.0, math.sqrt(h)))


def _club_coords(session: Any) -> Tuple[float, float]:
    team = (getattr(session, "team_by_id", None) or {}).get(str(getattr(session, "user_team_id", "") or ""))
    city = f"{getattr(team, 'city', '') or ''}".strip().lower()
    for key, xy in _CLUB_COORDS.items():
        if city and (key in city or city in key):
            return xy
    return _CLUB_COORDS["toronto"]


def _place_xy(place: str) -> Tuple[float, float]:
    p = SCOUT_PLACES[place]
    return (float(p["lat"]), float(p["lon"]))


def _flight_cost(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return FLIGHT_BASE + FLIGHT_PER_KM * _km(a, b)


def _scout_posts(state: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    posts = state.get("scout_posts")
    return {k: v for k, v in posts.items() if isinstance(v, dict) and v.get("place") in SCOUT_PLACES} if isinstance(posts, dict) else {}


def _posted_places(state: Mapping[str, Any]) -> set:
    return {str(v["place"]) for v in _scout_posts(state).values()}


def _travel_cost(session: Any, state: Mapping[str, Any], places: Any) -> float:
    """One return flight per place. Nobody flies where a scout is already pinned."""
    home = _club_coords(session)
    here = _posted_places(state)
    return sum(_flight_cost(home, _place_xy(p)) for p in set(places) if p in SCOUT_PLACES and p not in here)


def _post_weekly(sc: Mapping[str, Any], place: str) -> int:
    fee = 0.75 + max(0.0, float(sc.get("quality") or 70) - 55.0) / 40.0 * 0.6
    return int(round(float(SCOUT_PLACES[place]["weekly"]) * fee / 100.0) * 100)


def _post_flight(session: Any, state: Mapping[str, Any], sid: str, place: str) -> int:
    """From wherever he is now: Sweden to Finland is a short hop, home to Russia is not."""
    cur = _scout_posts(state).get(sid)
    if cur and cur["place"] == place:
        return 0
    origin = _place_xy(cur["place"]) if cur else _club_coords(session)
    return int(round(_flight_cost(origin, _place_xy(place)) / 100.0) * 100)


def _post_mult(sc: Mapping[str, Any], place: str, brief: str = "") -> float:
    mult = float(sc.get("speed_mult") or 1.0)
    spec = str(sc.get("region") or "")
    if spec == SCOUT_PLACES[place]["region"] or (spec == "Goaltending" and brief == "goalie"):
        mult *= REGION_SPECIALIST_BONUS
    return mult


def _brief_ok(entry: Mapping[str, Any], brief: str, pick: int) -> bool:
    pos = str(entry.get("position") or "").upper()
    rank = int(entry.get("rank") or 999)
    if brief == "our_range":
        return abs(rank - max(1, pick)) <= 14 or abs(rank - pick - 32) <= 14
    if brief == "sleepers":
        return rank >= 65
    if brief == "defense":
        return pos in ("D", "LD", "RD")
    if brief == "goalie":
        return pos == "G"
    if brief == "character":
        return bool(entry.get("character_concerns")) or str(entry.get("risk") or "").startswith("High")
    return True


def _spend(session: Any, state: Dict[str, Any], label: str, amount: float) -> None:
    state["used_budget"] = float(state.get("used_budget") or 0.0) + float(amount)
    led = state.setdefault("budget_ledger", [])
    led.append({"day": int(getattr(session, "calendar_cursor", 0) or 0), "label": label, "amount": -int(round(amount))})
    state["budget_ledger"] = led[-40:]


def pin_scout(session: Any, scout_id: str, place: str, brief: str = "best") -> Dict[str, Any]:
    """Send a scout to a place. Pays the flight and the first week now."""
    state = _ensure_scouting_state(session)
    _sync_scouting_class(session, state, _draft_entries(session, background=True))
    sync_desk_budget(session)
    sc = _scout_lookup(session, scout_id)
    if sc is None:
        return {"ok": False, "message": "No such scout."}
    if place not in SCOUT_PLACES:
        return {"ok": False, "message": "Pick a place on the globe first."}
    brief = brief if brief in POST_BRIEFS else "best"
    sid = str(sc["id"])
    posts = dict(_scout_posts(state))
    cur = int(getattr(session, "calendar_cursor", 0) or 0)
    label = SCOUT_PLACES[place]["label"]
    if posts.get(sid, {}).get("place") == place:
        posts[sid] = {**posts[sid], "brief": brief, "working": []}
        state["scout_posts"] = posts
        return {"ok": True, "message": f"{sc['name']} stays in {label}: {POST_BRIEFS[brief].lower()}."}
    flight, weekly = _post_flight(session, state, sid, place), _post_weekly(sc, place)
    left = float(state.get("budget") or 0.0) - float(state.get("used_budget") or 0.0)
    if flight + weekly > left:
        return {"ok": False, "message": f"Not enough scouting budget: that trip is ${flight + weekly:,.0f} and ${max(0.0, left):,.0f} is left."}
    _spend(session, state, f"{sc['name']} to {label}", flight + weekly)
    posts[sid] = {"place": place, "brief": brief, "since": cur, "weeks_paid": 1, "working": []}
    state["scout_posts"] = posts
    if isinstance(state.get("scout_objectives"), dict):
        state["scout_objectives"].pop(sid, None)
    _log_scouting(session, state, "assign", f"{sc['name']} flew to {label}", cost=int(flight + weekly))
    invalidate_session_payload_caches(session, "scouting_meta")
    return {"ok": True, "message": f"{sc['name']} is on the way to {label}."}


def recall_scout(session: Any, scout_id: str) -> Dict[str, Any]:
    state = _ensure_scouting_state(session)
    sc = _scout_lookup(session, scout_id)
    posts = dict(_scout_posts(state))
    if sc is None or str(sc["id"]) not in posts:
        return {"ok": False, "message": "That scout is already home."}
    gone = posts.pop(str(sc["id"]))
    state["scout_posts"] = posts
    _log_scouting(session, state, "assign", f"{sc['name']} came home from {SCOUT_PLACES[gone['place']]['label']}")
    return {"ok": True, "message": f"{sc['name']} is home. His weekly bill stops."}


def _charge_scout_posts(session: Any, state: Dict[str, Any], cur: int) -> bool:
    """Weekly bill for each pinned scout. When the money runs out he comes home."""
    posts = dict(_scout_posts(state))
    changed = False
    for sid, post in list(posts.items()):
        since = int(post.get("since") or 0)
        if since > cur:  # calendar rolled over to a new season
            post = {**post, "since": cur, "weeks_paid": 1}
            posts[sid], changed = post, True
            continue
        due = (cur - since) // 7 + 1
        sc = _scout_lookup(session, sid)
        while sc is not None and int(post.get("weeks_paid") or 1) < due:
            weekly = _post_weekly(sc, post["place"])
            changed = True
            if float(state.get("used_budget") or 0.0) + weekly > float(state.get("budget") or 0.0):
                posts.pop(sid, None)
                _log_scouting(session, state, "assign", f"Out of money: {sc['name']} came home from {SCOUT_PLACES[post['place']]['label']}")
                break
            _spend(session, state, f"{sc['name']}, week in {SCOUT_PLACES[post['place']]['label']}", weekly)
            post = {**post, "weeks_paid": int(post.get("weeks_paid") or 1) + 1}
            posts[sid] = post
    if changed:
        state["scout_posts"] = posts
    return changed


# --------------------------------------------------------------------------- topics
# One question about one prospect. Three looks each; every look narrows the answer.
SCOUT_TOPICS: Dict[str, Dict[str, Any]] = {
    "current": {"label": "Current overall", "ask": "How good is he today?", "base": 16_000, "gain": 8.0, "travel": True, "channel": "visit"},
    "potential": {"label": "Potential", "ask": "How good can he get?", "base": 20_000, "gain": 8.0, "travel": True, "channel": "visit"},
    "skills": {"label": "Skills", "ask": "What does he do well?", "base": 12_000, "gain": 7.0, "travel": False, "channel": "film"},
    "character": {"label": "Character", "ask": "What kind of person is he?", "base": 9_000, "gain": 5.0, "travel": True, "channel": "talk"},
    "outlook": {"label": "Future outlook", "ask": "Will he get there, and when?", "base": 14_000, "gain": 5.0, "travel": False, "channel": "film"},
}
TOPIC_LOOKS = 3
TOPIC_LOOK_PRICE = (1.0, 1.3, 1.7)
TOPIC_HALF_WIDTH = (8.0, 5.0, 2.5)
_TOPIC_CONFIDENCE = ("First look", "Good read", "Locked in")


def _topic_cost(session: Any, state: Mapping[str, Any], entry: Mapping[str, Any], topic: str, looks: int) -> int:
    t = SCOUT_TOPICS[topic]
    cost = float(t["base"]) * TOPIC_LOOK_PRICE[min(looks, TOPIC_LOOKS - 1)]
    if t["travel"]:
        cost += _travel_cost(session, state, [place_for(entry)])
    return int(round(cost / 100.0) * 100)


def _topic_scout(session: Any, state: Mapping[str, Any], entry: Mapping[str, Any]) -> Dict[str, Any]:
    """The scout pinned where he plays, else the one who knows the region best."""
    place = place_for(entry)
    pool = _scout_pool(session)
    there = [sc for sc in pool if _scout_posts(state).get(str(sc["id"]), {}).get("place") == place]
    if there:
        return max(there, key=lambda sc: float(sc.get("accuracy") or 0))
    region = SCOUT_PLACES[place]["region"]
    if str(entry.get("position") or "").upper() == "G":
        region = "Goaltending"
    match = [sc for sc in pool if str(sc.get("region")) == region]
    return (match or pool)[0]


def _ceiling_role(v: float, pos: str) -> str:
    if pos == "G":
        return "Star starter" if v >= 88 else "NHL starter" if v >= 82 else "NHL backup" if v >= 76 else "AHL goalie"
    if pos in ("D", "LD", "RD"):
        return "Number one defenceman" if v >= 88 else "Top-four defenceman" if v >= 82 else "Third-pair defenceman" if v >= 76 else "AHL defenceman"
    return "First-line star" if v >= 88 else "Top-six forward" if v >= 82 else "Bottom-six forward" if v >= 76 else "AHL forward"


def _topic_report(session: Any, sc: Mapping[str, Any], entry: Mapping[str, Any], pid: str, topic: str, looks: int) -> Optional[Dict[str, Any]]:
    """What the scout writes down. Better scouts give tighter, truer answers."""
    priv = _private_record(session, pid)
    skills = priv.get("skills") if isinstance(priv.get("skills"), dict) else {}
    pers = SCOUT_PERSONALITIES.get(_scout_personality(session, sc), {})
    channel = str(SCOUT_TOPICS[topic]["channel"])
    skill_scale = 0.5 + (100.0 - float(sc.get("accuracy") or 75)) / 40.0
    half = TOPIC_HALF_WIDTH[max(0, min(TOPIC_LOOKS, looks) - 1)] * skill_scale * float(pers.get(f"{channel}_noise", 1.0))
    lean = float(pers.get("lean", 0.0)) * half / 8.0
    pos = str(entry.get("position") or "").upper()

    def read(value: Any, seed: str, with_lean: bool = False) -> Optional[float]:
        try:
            v = float(value)
        except (TypeError, ValueError):
            return None
        u = (abs(_stable_hash(f"{pid}|{seed}|{sc.get('id')}|topic")) % 2001) / 1000.0 - 1.0
        return max(30.0, min(99.0, v + u * half * 0.9 + (lean if with_lean else 0.0)))

    true_ovr = priv.get("true_ovr") if priv.get("true_ovr") is not None else entry.get("true_ovr")
    true_pot = priv.get("true_potential") if priv.get("true_potential") is not None else entry.get("potential_score")
    out: Dict[str, Any] = {"topic": topic, "looks": looks, "confidence": _TOPIC_CONFIDENCE[max(0, min(TOPIC_LOOKS, looks) - 1)],
                           "scout": str(sc.get("name") or ""), "detail": ""}

    if topic in ("current", "potential"):
        mid = read(true_ovr if topic == "current" else true_pot, topic, topic == "potential")
        if mid is None:
            return None
        lo, hi = int(round(max(30.0, mid - half))), int(round(min(99.0, mid + half)))
        out.update({"low": lo, "high": hi, "headline": f"{lo}–{hi}" if hi > lo else str(lo)})
        if topic == "potential":
            out["detail"] = _ceiling_role(mid, pos)
        else:
            out["detail"] = "NHL-ready now" if mid >= 74 else "A year or two from pro hockey" if mid >= 64 else "Needs years of junior or AHL time"
        return out

    if topic == "skills":
        names = (
            {"hockey_iq": "reading the play", "poise": "composure", "compete": "battle", "consistency": "consistency", "physical": "athleticism"}
            if pos == "G" else
            {"skating": "skating", "shooting": "shot", "passing": "passing", "defense": "defending", "physical": "strength", "hockey_iq": "hockey sense"}
        )
        reads = sorted(((read(skills.get(k), k), n) for k, n in names.items() if skills.get(k) is not None), key=lambda x: -(x[0] or 0))
        if not reads:
            return None
        out["headline"] = f"Best: {reads[0][1]}"
        if looks == 2:
            out["detail"] = f"Also {reads[1][1]}. Weakest: {reads[-1][1]}." if len(reads) > 2 else ""
        elif looks >= 3:
            out["detail"] = ", ".join(f"{n} {int(round(v or 0))}" for v, n in reads)
        else:
            out["detail"] = "Watch more tape to find the weak spot."
        return out

    traits = [(k, n) for k, n in (("compete", "work rate"), ("coachability", "coachability"), ("consistency", "consistency"), ("poise", "composure")) if skills.get(k) is not None]
    if not traits:
        return None
    flagged = bool(entry.get("character_concerns"))
    vals = [(read(skills.get(k), f"char:{k}") or 0.0, n) for k, n in traits]
    score = sum(v for v, _ in vals) / len(vals) - (22.0 if flagged else 0.0)
    if topic == "character":
        out["headline"] = "Leader" if score >= 80 else "Good character" if score >= 65 else "Some questions" if score >= 53 else "Red flag"
        vals.sort(key=lambda x: -x[0])
        if looks == 2:
            out["detail"] = f"Best trait: {vals[0][1]}. Biggest worry: {vals[-1][1]}."
        elif looks >= 3:
            out["detail"] = ", ".join(f"{n} {int(round(v))}" for v, n in vals) + (". Off-ice worries are real." if flagged else ".")
        else:
            out["detail"] = "Talk to his coaches to learn why."
        return out

    try:
        gap = max(0.0, float(true_pot) - float(true_ovr))
    except (TypeError, ValueError):
        return None
    u = (abs(_stable_hash(f"{pid}|outlook|{sc.get('id')}|topic")) % 2001) / 1000.0 - 1.0
    chance = 56.0 + (score - 66.0) * 0.9 - (gap - 16.0) * 1.1 + u * half * 1.6
    out["headline"] = "Likely to reach his ceiling" if chance >= 60 else "Could go either way" if chance >= 42 else "Long shot"
    eta = entry.get("nhl_eta")
    eta_txt = str((eta.get("label") if isinstance(eta, Mapping) else eta) or "").strip()
    if not eta_txt or eta_txt.upper() == "TBD":
        need = 74.0 - float(true_ovr)
        eta_txt = "now" if need <= 0 else f"in {max(1, min(6, int(math.ceil(need / 3.0))))} years"
    elif eta_txt.isdigit():
        eta_txt = f"in {eta_txt}"
    if looks == 1:
        out["detail"] = "Track him longer for a timeline."
    else:
        out["detail"] = f"NHL {eta_txt}." if not eta_txt.lower().startswith("nhl") else f"{eta_txt}."
        if looks >= 3:
            out["detail"] += f" Most likely role: {_ceiling_role((read(true_pot, 'potential', True) or 70.0) - (6.0 if chance < 50 else 2.0), pos).lower()}."
    return out


def scout_topic(session: Any, prospect_id: str, topic: str) -> Dict[str, Any]:
    """Answer one question about one prospect and grow his file a little."""
    state = _ensure_scouting_state(session)
    if topic not in SCOUT_TOPICS:
        return {"ok": False, "message": "Pick what to scout first."}
    entries = _draft_entries(session)
    _sync_scouting_class(session, state, entries)
    sync_desk_budget(session)
    pid = str(prospect_id or "")
    entry = next((e for e in entries if str(e.get("key") or "") == pid), None)
    if entry is None:
        return {"ok": False, "message": "That prospect is no longer in this class."}
    overlay = _prospect_overlay(state, pid)
    topics = dict(overlay.get("topics") or {}) if isinstance(overlay.get("topics"), dict) else {}
    done = int((topics.get(topic) or {}).get("looks") or 0)
    if done >= TOPIC_LOOKS:
        return {"ok": False, "message": "Your staff already knows all there is to know here."}
    cost = _topic_cost(session, state, entry, topic, done)
    left = float(state.get("budget") or 0.0) - float(state.get("used_budget") or 0.0)
    if cost > left:
        return {"ok": False, "message": f"Not enough scouting budget: this costs ${cost:,.0f} and ${max(0.0, left):,.0f} is left."}
    sc = _topic_scout(session, state, entry)
    report = _topic_report(session, sc, entry, pid, topic, done + 1)
    if report is None:
        return {"ok": False, "message": "There isn't enough to go on yet. Nothing was charged."}
    try:
        report["date"] = _calendar_iso(session, int(getattr(session, "calendar_cursor", 0) or 0))
    except Exception:
        report["date"] = ""
    topics[topic] = report
    month = _draft_franchise_date_context(session).get("month")
    before = _scouted_pct(entry, overlay, month)
    after = min(100.0, before + float(SCOUT_TOPICS[topic]["gain"]))
    patch: Dict[str, Any] = {"topics": topics, "scouted_percentage": round(after, 1)}
    try:
        _add_evidence(session, state, pid, entry, {"current": "live_viewing", "skills": "film_study", "character": "interview"}.get(topic, ""), patch, scout=sc)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    _set_prospect_overlay(state, pid, patch)
    _spend(session, state, f"{entry.get('name') or 'Prospect'}: {SCOUT_TOPICS[topic]['label'].lower()}", cost)
    _maybe_award_discovery(session, state, pid, {**overlay, **patch}, entry, after)
    _log_scouting(session, state, "action", f"{sc.get('name')} on {entry.get('name')}. {SCOUT_TOPICS[topic]['label']}: {report['headline']}", cost=cost, prospect_id=pid)
    invalidate_session_payload_caches(session, "scouting_action")
    return {"ok": True, "message": f"{SCOUT_TOPICS[topic]['label']}: {report['headline']}.", "report": report, "file": round(after, 1),
            "used_budget": state["used_budget"]}


def _map_payload(session: Any, state: Dict[str, Any], entries: List[Mapping[str, Any]], scouts: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Everything the globe and the topic panel need, priced by the same code that charges."""
    where: Dict[str, str] = {}
    agg = {k: {"prospects": 0, "top64": 0, "file": 0.0} for k in SCOUT_PLACES}
    month = _draft_franchise_date_context(session).get("month")
    for e in entries:
        pid = str(e.get("key") or e.get("id") or "")
        if not pid:
            continue
        pl = place_for(e)
        where[pid] = pl
        row = agg[pl]
        row["prospects"] += 1
        row["file"] += _scouted_pct(e, _prospect_overlay(state, pid), month)
        if int(e.get("rank") or 999) <= 64:
            row["top64"] += 1
    posts = _scout_posts(state)
    cur = int(getattr(session, "calendar_cursor", 0) or 0)
    weekly_total = 0
    for sc in scouts:
        sid = str(sc.get("id") or "")
        sc["flights"] = {p: _post_flight(session, state, sid, p) for p in SCOUT_PLACES}
        sc["weekly"] = {p: _post_weekly(sc, p) for p in SCOUT_PLACES}
        post = posts.get(sid)
        sc["post"] = None
        if post:
            weekly_total += sc["weekly"][post["place"]]
            sc["post"] = {"place": post["place"], "label": SCOUT_PLACES[post["place"]]["label"], "brief": post.get("brief") or "best",
                          "days": max(0, cur - int(post.get("since") or 0)), "weekly": sc["weekly"][post["place"]],
                          "working": list(post.get("working") or [])[:POST_WORKLOAD]}
    home = _club_coords(session)
    here = _posted_places(state)
    return {
        "places": [
            {"id": k, "label": v["label"], "region": v["region"], "lat": v["lat"], "lon": v["lon"], "prospects": agg[k]["prospects"],
             "top64": agg[k]["top64"], "average_file": round(agg[k]["file"] / max(1, agg[k]["prospects"]), 0),
             "travel": 0 if k in here else int(round(_flight_cost(home, _place_xy(k)) / 100.0) * 100)}
            for k, v in SCOUT_PLACES.items()
        ],
        "club_xy": {"lat": home[0], "lon": home[1]},
        "prospect_places": where,
        "post_briefs": [{"key": k, "label": v} for k, v in POST_BRIEFS.items()],
        "post_workload": POST_WORKLOAD,
        "weekly_spend": weekly_total,
        "topics": [{"key": k, "label": t["label"], "ask": t["ask"], "travel": t["travel"],
                    "prices": [int(round(t["base"] * m / 100.0) * 100) for m in TOPIC_LOOK_PRICE]} for k, t in SCOUT_TOPICS.items()],
        "departments": _department_table(session),
    }


def _own_department_quality(session: Any) -> float:
    pool = _scout_pool(session)
    return round(sum(float(sc.get("quality") or 70) for sc in pool) / max(1, len(pool)), 1)


def _department_table(session: Any) -> List[Dict[str, Any]]:
    uid = str(getattr(session, "user_team_id", "") or "")
    teams = getattr(session, "team_by_id", None) or {}
    rows = []
    for tid, prof in ensure_team_scouting_profiles(session).items():
        team = teams.get(str(tid))
        name = f"{getattr(team, 'city', '') or ''} {getattr(team, 'name', '') or ''}".strip() or str(tid)
        rows.append({
            "team_id": str(tid), "name": name, "mine": str(tid) == uid,
            "quality": int(round(_own_department_quality(session) if str(tid) == uid else float(prof.get("scouting_quality") or 60))),
            "strong": (prof.get("regional_strengths") or [""])[0],
        })
    rows.sort(key=lambda r: -r["quality"])
    for i, r in enumerate(rows):
        r["rank"] = i + 1
    return rows


def _scout_seed(session: Any, sid: str) -> int:
    return abs(_stable_hash(f"{getattr(session, 'session_id', '')}|staff|{sid}"))


def _scout_personality(session: Any, sc: Mapping[str, Any]) -> str:
    sid = str(sc.get("id") or "")
    if str(sc.get("region") or "") == "Goaltending":
        return "skeptic" if _scout_seed(session, sid) % 2 else "tools"
    keys = list(SCOUT_PERSONALITIES.keys())
    return keys[_scout_seed(session, sid) % len(keys)]


def _scout_track_record(session: Any, sc: Mapping[str, Any]) -> Dict[str, Any]:
    h = _scout_seed(session, str(sc.get("id") or ""))
    q = int(sc.get("quality") or 70)
    years = 3 + h % 21
    calls = 8 + years * (2 + (h >> 3) % 3)
    hit = max(28, min(74, int(round(30 + (q - 55) * 0.95 + ((h >> 5) % 9) - 4))))
    r_find = 3 + (h >> 7) % 5
    r_miss = 2 + (h >> 9) % 4
    return {
        "years": years,
        "calls": calls,
        "hit_rate": hit,
        "best_find": _TRACK_FINDS[(h >> 11) % len(_TRACK_FINDS)].format(r=r_find),
        "biggest_miss": _TRACK_MISSES[(h >> 13) % len(_TRACK_MISSES)].format(r=r_miss),
    }


def _decorate_scouts(session: Any, state: Mapping[str, Any], scouts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    objectives = state.get("scout_objectives") if isinstance(state.get("scout_objectives"), dict) else {}
    reports = list(state.get("objective_reports") or [])
    disc_ids = {str(d.get("prospect_id")) for d in (state.get("discoveries") or []) if isinstance(d, dict)}
    prospects = state.get("prospects") if isinstance(state.get("prospects"), dict) else {}
    for sc in scouts:
        sid = str(sc.get("id") or "")
        key = _scout_personality(session, sc)
        p = SCOUT_PERSONALITIES[key]
        sc["personality"] = {"key": key, "label": p["label"], "blurb": p["blurb"]}
        sc["track_record"] = _scout_track_record(session, sc)
        obj = objectives.get(sid) if isinstance(objectives.get(sid), dict) else None
        if obj and obj.get("key") in SCOUT_OBJECTIVES:
            o = SCOUT_OBJECTIVES[obj["key"]]
            sc["objective"] = {"key": obj["key"], "label": o["label"], "blurb": o["blurb"], "working": list(obj.get("working") or [])[:OBJECTIVE_WORKLOAD]}
        else:
            sc["objective"] = None
        names = {sid.lower(), str(sc.get("name") or "").lower()}
        mine = [pid for pid, ov in prospects.items() if isinstance(ov, dict) and str(ov.get("evidence_scout") or ov.get("assigned_scout") or "").strip().lower() in names]
        sc["season"] = {
            "reports": sum(1 for r in reports if str(r.get("scout_id")) == sid),
            "files": len(mine),
            "discoveries": sum(1 for pid in mine if pid in disc_ids),
        }
    return scouts


def _objective_matches(entry: Mapping[str, Any], key: str, scout_region: str, pick: int) -> bool:
    pos = str(entry.get("position") or "").upper()
    rank = int(entry.get("rank") or 999)
    region = str(entry.get("region") or "") or _region_for_country(str(entry.get("country") or ""))
    goalie_scout = scout_region == "Goaltending"
    if key == "goalie":
        return pos == "G" and rank <= 200 and (goalie_scout or region == scout_region)
    if goalie_scout:
        return pos == "G" and rank <= 224
    if region != scout_region:
        return False
    if pos == "G":
        return False
    if key == "verify_top":
        return rank <= 40
    if key == "our_range":
        return abs(rank - max(1, pick)) <= 12
    if key == "sleepers":
        return 65 <= rank <= 250
    if key == "defense":
        return pos == "D" and rank <= 160
    if key == "character":
        flag = bool(entry.get("character_concerns")) or str(entry.get("translation_risk") or "") == "High" or str(entry.get("risk") or "").startswith("High")
        return flag and rank <= 200
    return False


def _objective_targets(session: Any, state: Dict[str, Any], entries: List[Mapping[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """pid -> scout dict for files being pulled forward by an objective today."""
    objectives = state.get("scout_objectives") if isinstance(state.get("scout_objectives"), dict) else {}
    posts = _scout_posts(state)
    if not objectives and not posts:
        return {}
    try:
        pick = int(_projected_pick(session) or 16)
    except Exception:
        pick = 16
    prospects = state.get("prospects") if isinstance(state.get("prospects"), dict) else {}
    out: Dict[str, Dict[str, Any]] = {}
    for sc in _scout_pool(session):
        sid = str(sc.get("id") or "")
        post = posts.get(sid)
        if post:
            brief = str(post.get("brief") or "best")
            rows = []
            for e in entries:
                pid = str(e.get("key") or e.get("id") or "")
                if not pid or pid in out or place_for(e) != post["place"] or not _brief_ok(e, brief, pick):
                    continue
                ov = prospects.get(pid) if isinstance(prospects.get(pid), dict) else {}
                pct = float(ov.get("scouted_percentage") or 0.0)
                if pct < 100.0:
                    # Get everyone to a first real read before finishing anybody's file.
                    rows.append((0 if pct < DRAFT_OVR_REVEAL_THRESHOLD else 1, int(e.get("rank") or 999), pid))
            rows.sort()
            post["working"] = [pid for _, _, pid in rows[:POST_WORKLOAD]]
            helper = {**sc, "_post_mult": _post_mult(sc, post["place"], brief)}
            for pid in post["working"]:
                out[pid] = helper
            continue
        obj = objectives.get(sid)
        if not isinstance(obj, dict) or obj.get("key") not in SCOUT_OBJECTIVES:
            continue
        pool = []
        for e in entries:
            pid = str(e.get("key") or e.get("id") or "")
            if not pid or pid in out:
                continue
            ov = prospects.get(pid) if isinstance(prospects.get(pid), dict) else {}
            if float(ov.get("scouted_percentage") or 0.0) >= _objective_cap(obj["key"])[0]:
                continue
            if _objective_matches(e, obj["key"], str(sc.get("region") or ""), pick):
                pool.append((int(e.get("rank") or 999), pid))
        pool.sort()
        working = [pid for _, pid in pool[:OBJECTIVE_WORKLOAD]]
        obj["working"] = working
        for pid in working:
            out[pid] = sc
    return out


def _scout_read(session: Any, sc: Mapping[str, Any], true_val: Any, channel: str, seed: str) -> Optional[int]:
    """A scout's read of one hidden number: truth + accuracy-scaled noise + his lean."""
    try:
        t = float(true_val)
    except (TypeError, ValueError):
        return None
    p = SCOUT_PERSONALITIES.get(_scout_personality(session, sc), {})
    acc = float(sc.get("accuracy") or 75)
    spread = max(1.5, (100.0 - acc) / 3.2) * float(p.get(f"{channel}_noise", 1.0))
    u = (abs(_stable_hash(seed)) % 10_000) / 10_000.0
    noise = (u * 2.0 - 1.0) * spread
    return int(round(max(25.0, min(99.0, t + noise + float(p.get("lean", 0.0)) * 0.6))))


_EVIDENCE_PLAN = {
    # channel, [(skill key, what it is called on the file)]
    "visit": ("visit", [("skating", "Skating"), ("physical", "Strength & battles"), ("compete", "Compete")]),
    "film": ("film", [("hockey_iq", "Hockey sense"), ("passing", "Playmaking"), ("shooting", "Shot & release"), ("defense", "Positioning")]),
    "talk": ("talk", [("coachability", "Coachability"), ("work_ethic", "Work habits"), ("mental_toughness", "Maturity")]),
    "workout": ("visit", [("skating", "Speed testing"), ("physical", "Strength testing")]),
}
_ACTION_EVIDENCE = {
    "live_viewing": "visit", "player_focus": "visit", "private_workout": "workout", "combine": "workout",
    "film_study": "film", "video_review": "film", "analytics_deep_dive": "film",
    "interview": "talk", "dinner": "talk", "character_check": "talk",
}
_SOURCE_LABEL = {"visit": "In person", "film": "Tape", "talk": "Interview", "workout": "Testing"}


def _grade_word(v: int) -> str:
    return "Elite" if v >= 90 else "Plus" if v >= 80 else "Average" if v >= 68 else "Below average" if v >= 55 else "Weak"


def _add_evidence(session: Any, state: Dict[str, Any], pid: str, entry: Mapping[str, Any], action: str, patch: Dict[str, Any], scout: Optional[Mapping[str, Any]] = None) -> None:
    kind = _ACTION_EVIDENCE.get(action)
    if not kind:
        return
    channel, plan = _EVIDENCE_PLAN[kind]
    overlay = _prospect_overlay(state, pid)
    sc = scout or _scout_lookup(session, str(overlay.get("assigned_scout") or "")) or (_scout_pool(session) or [{}])[0]
    priv = _private_record(session, pid)
    skills = priv.get("skills") if isinstance(priv.get("skills"), dict) else {}
    cur = int(getattr(session, "calendar_cursor", 0) or 0)
    try:
        iso = _calendar_iso(session, cur)
    except Exception:
        iso = ""
    ev = list(patch.get("evidence") or overlay.get("evidence") or [])
    for key, label in plan:
        true_val = skills.get(key) if isinstance(skills, dict) else None
        if true_val is None:
            true_val = entry.get(key)
        read = _scout_read(session, sc, true_val, channel, f"{pid}|{key}|{sc.get('id')}|{cur}")
        if read is None:
            continue
        ev = [x for x in ev if not (x.get("trait") == label and x.get("source") == _SOURCE_LABEL[kind])]
        ev.append({"source": _SOURCE_LABEL[kind], "kind": kind, "trait": label, "grade": _grade_word(read), "read": read,
                   "scout": str(sc.get("name") or ""), "date": iso})
    patch["evidence"] = ev[-18:]
    patch["evidence_scout"] = str(sc.get("id") or "")


def _file_objective_report(session: Any, state: Dict[str, Any], sc: Mapping[str, Any], entry: Mapping[str, Any], pid: str, entries: List[Mapping[str, Any]]) -> None:
    sid = str(sc.get("id") or "")
    obj = (state.get("scout_objectives") or {}).get(sid) or {"key": (_scout_posts(state).get(sid) or {}).get("brief")}
    priv = _private_record(session, pid)
    rank = int(entry.get("rank") or 999)
    read = _scout_read(session, sc, priv.get("true_potential") or entry.get("potential_score"), "visit", f"{pid}|report|{sid}")
    # What players ranked around here usually turn into (median of ranks ±12): the
    # verdict says whether the public rank undersells or oversells him.
    near = []
    for e in entries:
        try:
            if abs(int(e.get("rank") or 999) - rank) <= 12:
                tv = _private_record(session, str(e.get("key") or "")).get("true_potential")
                if tv is not None:
                    near.append(float(tv))
        except (TypeError, ValueError):
            continue
    near.sort()
    pub = near[len(near) // 2] if near else 0.0
    gap = (read or 0) - pub if pub else 0
    verdict = "Better than the public board" if gap >= 4 else "Buyer beware" if gap <= -4 else "Matches the public read"
    try:
        iso = _calendar_iso(session, int(getattr(session, "calendar_cursor", 0) or 0))
    except Exception:
        iso = ""
    rep = {"scout_id": sid, "scout": str(sc.get("name") or ""), "objective": obj.get("key"),
           "prospect_id": pid, "name": str(entry.get("name") or ""), "rank": rank,
           "position": str(entry.get("position") or ""), "league": str(entry.get("league_display") or entry.get("league") or ""),
           "verdict": verdict, "ceiling_read": read, "date": iso}
    reps = [r for r in list(state.get("objective_reports") or []) if str(r.get("prospect_id")) != pid]
    reps.append(rep)
    state["objective_reports"] = reps[-OBJECTIVE_REPORTS_MAX:]
    _log_scouting(session, state, "objective",
                  f"{rep['scout']} reports on {rep['name']} (#{rank} {rep['position']}): {verdict.lower()}.",
                  prospect_id=pid)


def set_scout_objective(session: Any, scout_id: str, key: str) -> Dict[str, Any]:
    state = _ensure_scouting_state(session)
    sc = _scout_lookup(session, scout_id)
    if sc is None:
        return {"ok": False, "message": "No such scout."}
    objs = state.get("scout_objectives") if isinstance(state.get("scout_objectives"), dict) else {}
    sid = str(sc.get("id"))
    if not key or key == "none":
        objs.pop(sid, None)
        msg = f"{sc.get('name')} is back on your assignment list."
    elif key not in SCOUT_OBJECTIVES:
        return {"ok": False, "message": "Unknown objective."}
    else:
        objs[sid] = {"key": key, "since": int(getattr(session, "calendar_cursor", 0) or 0), "working": []}
        msg = f"{sc.get('name')}: {SCOUT_OBJECTIVES[key]['label'].lower()}."
    state["scout_objectives"] = objs
    try:
        _objective_targets(session, state, _draft_entries(session, background=True))
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    session._cached_scouting_prospects_payload = None
    return {"ok": True, "message": msg, "scouts": _decorate_scouts(session, state, _scout_pool(session))}
