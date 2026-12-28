"""Ratings model v2: sub-ratings describe the player; headline chapters are their conclusion.

Three rules this module enforces:

1. **Sub-ratings are the truth.** ``player.ratings`` holds every skill (wrist shot
   power, gap control, edge work...). The sim reads them; the UI shows them.
2. **Headline chapters are weighted averages of named sub-ratings.** Offence is
   literally the weighted mean of the shooting, playmaking and puck-skill rows the
   dossier lists under it. Nothing random, nothing stretched.
3. **Traits are not talent.** Personality, durability, discipline, aggression and
   clutch-type intangibles are drawn independently of OVR, stay out of OVR, and are
   never moved by skill growth or decline.

Generation builds a real shape: archetype offsets, a personal tilt per category,
correlated sub-skill factors (shot power, accuracy, speed, hands, size), a couple
of signature tools and a weakness, then solves the skill keys so OVR hits target.
"""
from __future__ import annotations

import math
import random
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

RATING_MIN = 20
RATING_MAX = 99

# ---------------------------------------------------------------------------
# Key catalogue
# ---------------------------------------------------------------------------

#: Goalie tools added in v2 (glove / blocker / stick chapters need real inputs).
NEW_GOALIE_KEYS: Tuple[str, ...] = (
    "g_glove",
    "g_blocker",
    "g_stick_handling",
    "g_lateral_movement",
    "g_screen_tracking",
    "g_consistency",
)

#: Not talent: generated independently of OVR, excluded from OVR, never moved by growth.
TRAIT_KEYS = frozenset(
    {
        "per_emotional_stability",
        "per_leadership",
        "per_media_handling",
        "per_professionalism",
        "per_team_chemistry",
        "st_big_game_performance",
        "st_consistency_variance",
        "st_dev_ceiling_modifier",
        "st_fan_influence",
        "st_injury_proneness_inv",
        "st_locker_room_impact",
        "st_momentum_impact",
        "st_pressure_handling",
        "st_rivalry_performance",
        "st_suspension_risk",
        "dev_coachability",
        "dev_growth_rate",
        "dev_learning_ability",
        "dev_work_ethic",
        "iqm_discipline",
        "iqm_clutch_factor",
        "iqm_confidence",
        "phy_aggression",
        "phy_durability",
        "phy_injury_resistance",
    }
)

CEILING_KEYS = frozenset({"dev_potential", "dev_ceiling", "true_potential"})
META_KEYS = frozenset({"_generated_profile"})

#: Readable names for every sub-rating.
LABELS: Dict[str, str] = {
    # Shooting
    "off_wrist_shot_accuracy": "Wrist Shot Accuracy",
    "off_wrist_shot_power": "Wrist Shot Power",
    "off_slap_shot_accuracy": "Slap Shot Accuracy",
    "off_slap_shot_power": "Slap Shot Power",
    "off_one_timer": "One-Timer",
    "off_finishing": "Finishing",
    "off_shot_iq": "Shot Selection",
    "off_shooting_under_pressure": "Shooting Under Pressure",
    "off_puck_placement": "Shot Placement",
    "off_deception": "Release Deception",
    "off_net_front_presence": "Net-Front Presence",
    "off_tip_deflection": "Tips & Deflections",
    "off_rebound_control_off": "Rebound Finishing",
    "off_offensive_awareness": "Offensive Awareness",
    "off_creativity": "Offensive Creativity",
    # Playmaking
    "pm_passing_accuracy": "Passing Accuracy",
    "pm_passing_speed": "Pass Speed",
    "pm_passing_vision": "Vision",
    "pm_playmaking_creativity": "Playmaking Creativity",
    "pm_assist_instinct": "Assist Instinct",
    "pm_puck_distribution": "Puck Distribution",
    "pm_give_and_go": "Give-and-Go",
    "pm_offensive_read": "Offensive Reads",
    "pm_offensive_anticipation": "Anticipation",
    "pm_decision_making": "Decision Making",
    "pm_reaction_time": "Reaction Time",
    "pm_tempo_control": "Tempo Control",
    # Puck skills
    "pc_stickhandling": "Stickhandling",
    "pc_puck_control": "Puck Control",
    "pc_deking": "Deking",
    "pc_tight_space_control": "Tight-Space Control",
    "pc_puck_protection": "Puck Protection",
    "pc_control_under_pressure": "Control Under Pressure",
    "pc_hand_eye_coordination": "Hand-Eye",
    "pc_creativity_puck": "Puck Creativity",
    # Defence
    "def_defensive_awareness": "Defensive Awareness",
    "def_defensive_reads": "Defensive Reads",
    "def_defensive_iq": "Defensive IQ",
    "def_body_positioning": "Body Positioning",
    "def_gap_control": "Gap Control",
    "def_containment_ability": "Containment",
    "def_net_coverage": "Net Coverage",
    "def_defensive_consistency": "Defensive Consistency",
    "def_stick_checking": "Stick Checking",
    "def_interception_skill": "Interceptions",
    "def_shot_blocking": "Shot Blocking",
    "def_board_battles": "Board Battles",
    "def_pressure_defense": "Pressure Defence",
    "def_backchecking_effort": "Backchecking",
    "def_pk_awareness": "Penalty Kill",
    "def_faceoffs": "Faceoffs",
    # Skating
    "skg_speed": "Top Speed",
    "skg_acceleration": "Acceleration",
    "skg_explosiveness": "Explosiveness",
    "skg_top_speed_control": "Control at Speed",
    "skg_transition_speed": "Transition Speed",
    "skg_agility": "Agility",
    "skg_edge_work": "Edge Work",
    "skg_pivot_speed": "Pivots",
    "skg_balance_skating": "Skating Balance",
    "skg_stride_efficiency": "Stride Efficiency",
    # Mental
    "iqm_hockey_iq": "Hockey IQ",
    "iqm_game_sense": "Game Sense",
    "iqm_awareness": "Awareness",
    "iqm_adaptability": "Adaptability",
    "iqm_composure": "Composure",
    "iqm_focus": "Focus",
    "iqm_consistency": "Consistency",
    "iqm_confidence": "Confidence",
    "iqm_clutch_factor": "Clutch",
    "iqm_discipline": "Discipline",
    # Physical
    "phy_strength": "Strength",
    "phy_balance": "Balance",
    "phy_checking": "Checking",
    "phy_physicality": "Physicality",
    "phy_endurance": "Endurance",
    "phy_stamina": "Stamina",
    "phy_recovery_rate": "Recovery",
    "phy_aggression": "Aggression",
    "phy_durability": "Durability",
    "phy_injury_resistance": "Injury Resistance",
    # Character / development
    "per_leadership": "Leadership",
    "per_professionalism": "Professionalism",
    "per_team_chemistry": "Teammate",
    "per_emotional_stability": "Emotional Stability",
    "per_media_handling": "Media Handling",
    "dev_work_ethic": "Work Ethic",
    "dev_coachability": "Coachability",
    "dev_learning_ability": "Learning Ability",
    "dev_growth_rate": "Growth Rate",
    "dev_potential": "Potential",
    "dev_ceiling": "Ceiling",
    # Intangibles
    "st_big_game_performance": "Big-Game Performer",
    "st_pressure_handling": "Handles Pressure",
    "st_rivalry_performance": "Rivalry Games",
    "st_momentum_impact": "Momentum Swinger",
    "st_consistency_variance": "Night-to-Night Consistency",
    "st_locker_room_impact": "Locker-Room Impact",
    "st_fan_influence": "Fan Favourite",
    "st_injury_proneness_inv": "Stays Healthy",
    "st_suspension_risk": "Suspension Risk",
    "st_dev_ceiling_modifier": "Late Bloomer",
    # Goalie
    "g_reflexes": "Reflexes",
    "g_positioning": "Positioning",
    "g_rebound_control_g": "Rebound Control",
    "g_athleticism": "Athleticism",
    "g_glove": "Glove",
    "g_blocker": "Blocker",
    "g_stick_handling": "Stick & Puck Play",
    "g_lateral_movement": "Lateral Movement",
    "g_screen_tracking": "Screen Tracking",
    "g_consistency": "Consistency",
}


def label_for(key: str) -> str:
    if key in LABELS:
        return LABELS[key]
    for pfx in ("off_", "pm_", "def_", "phy_", "skg_", "iqm_", "pc_", "dev_", "per_", "st_", "g_"):
        if key.startswith(pfx):
            return key[len(pfx):].replace("_", " ").title()
    return key.replace("_", " ").title()


# ---------------------------------------------------------------------------
# Headline chapters = weighted averages of these exact rows
# ---------------------------------------------------------------------------

Row = Tuple[str, float]

#: Listed under Defence, but a trade of its own: it counts in no headline number and not in the overall.
FACEOFF_KEY = "def_faceoffs"
Section = Tuple[str, Tuple[Row, ...]]

SKATER_CHAPTERS: Dict[str, Tuple[Section, ...]] = {
    "offence": (
        ("Shooting", (
            ("off_finishing", 1.3), ("off_wrist_shot_accuracy", 1.2), ("off_wrist_shot_power", 1.0),
            ("off_shot_iq", 1.0), ("off_one_timer", 0.8), ("off_slap_shot_power", 0.6),
            ("off_slap_shot_accuracy", 0.6), ("off_puck_placement", 0.9), ("off_deception", 0.8),
            ("off_shooting_under_pressure", 0.8), ("off_net_front_presence", 0.7),
            ("off_tip_deflection", 0.5), ("off_rebound_control_off", 0.6),
        )),
        ("Playmaking", (
            ("pm_passing_vision", 1.3), ("pm_passing_accuracy", 1.2), ("pm_playmaking_creativity", 1.0),
            ("pm_assist_instinct", 1.0), ("pm_offensive_read", 0.9), ("pm_puck_distribution", 0.8),
            ("pm_passing_speed", 0.7), ("pm_give_and_go", 0.6), ("off_offensive_awareness", 1.0),
            ("off_creativity", 0.8), ("pm_offensive_anticipation", 0.8),
        )),
        ("Puck Skills", (
            ("pc_stickhandling", 1.1), ("pc_puck_control", 1.1), ("pc_deking", 0.9),
            ("pc_tight_space_control", 0.9), ("pc_puck_protection", 0.8),
            ("pc_control_under_pressure", 0.9), ("pc_hand_eye_coordination", 0.7),
            ("pc_creativity_puck", 0.6),
        )),
    ),
    "defence": (
        ("Reads & Positioning", (
            ("def_defensive_awareness", 1.2), ("def_defensive_reads", 1.1), ("def_defensive_iq", 1.0),
            ("def_body_positioning", 1.1), ("def_gap_control", 1.1), ("def_containment_ability", 1.0),
            ("def_net_coverage", 0.9), ("def_defensive_consistency", 0.8),
        )),
        ("Stick & Battles", (
            ("def_stick_checking", 1.0), ("def_interception_skill", 1.0), ("def_shot_blocking", 0.8),
            ("def_board_battles", 0.9), ("def_pressure_defense", 0.8), ("def_backchecking_effort", 0.9),
        )),
        ("Special Teams & Draws", (
            ("def_pk_awareness", 0.7), ("def_faceoffs", 0.0),
        )),
    ),
    "transition": (
        ("Speed", (
            ("skg_speed", 1.2), ("skg_acceleration", 1.2), ("skg_explosiveness", 0.9),
            ("skg_transition_speed", 1.0), ("skg_top_speed_control", 0.8),
        )),
        ("Edges & Agility", (
            ("skg_agility", 1.1), ("skg_edge_work", 1.0), ("skg_pivot_speed", 0.9),
            ("skg_balance_skating", 0.8), ("skg_stride_efficiency", 0.7),
        )),
        ("Carrying the Puck", (
            ("pm_tempo_control", 0.6), ("pm_decision_making", 0.5),
        )),
    ),
    "mental": (
        ("Hockey Sense", (
            ("iqm_hockey_iq", 1.3), ("iqm_game_sense", 1.2), ("iqm_awareness", 1.1),
            ("iqm_adaptability", 0.8), ("pm_reaction_time", 0.7),
        )),
        ("Poise", (
            ("iqm_composure", 1.0), ("iqm_focus", 0.9), ("iqm_consistency", 1.0),
        )),
    ),
    "physical": (
        ("Strength & Contact", (
            ("phy_strength", 1.2), ("phy_checking", 1.0), ("phy_physicality", 1.0), ("phy_balance", 1.0),
        )),
        ("Engine", (
            ("phy_stamina", 1.0), ("phy_endurance", 1.0), ("phy_recovery_rate", 0.8),
        )),
    ),
    "character": (
        ("Leadership", (
            ("per_leadership", 1.3), ("per_professionalism", 1.1), ("per_team_chemistry", 1.0),
            ("per_emotional_stability", 0.9), ("per_media_handling", 0.4),
        )),
        ("Habits", (
            ("dev_work_ethic", 1.2), ("dev_coachability", 1.0), ("iqm_discipline", 0.9),
        )),
    ),
}

GOALIE_CHAPTERS: Dict[str, Tuple[Section, ...]] = {
    "glove": (
        ("Glove", (("g_glove", 1.6), ("g_reflexes", 1.0), ("g_screen_tracking", 0.6))),
    ),
    "blocker": (
        ("Blocker", (("g_blocker", 1.6), ("g_positioning", 1.0), ("g_rebound_control_g", 0.7))),
    ),
    "stick": (
        ("Stick & Puck Play", (("g_stick_handling", 1.6), ("g_rebound_control_g", 0.6), ("g_lateral_movement", 0.5))),
    ),
}

#: Shown under the chapters as their own panels; not part of any chapter number.
INTANGIBLE_ROWS: Tuple[str, ...] = (
    "st_big_game_performance", "iqm_clutch_factor", "st_pressure_handling", "iqm_confidence",
    "st_rivalry_performance", "st_momentum_impact", "st_consistency_variance",
    "st_locker_room_impact", "st_fan_influence", "phy_aggression", "st_suspension_risk",
)
HEALTH_ROWS: Tuple[str, ...] = ("phy_durability", "phy_injury_resistance", "st_injury_proneness_inv")
GROWTH_ROWS: Tuple[str, ...] = ("dev_growth_rate", "dev_learning_ability", "st_dev_ceiling_modifier")
GOALIE_ATHLETIC_ROWS: Tuple[str, ...] = ("g_athleticism", "g_lateral_movement", "g_reflexes", "g_positioning", "g_consistency")


def _pos_str(position: Any) -> str:
    return str(getattr(position, "value", position) or "").upper()


def player_position(player: Any) -> str:
    ident = getattr(player, "identity", None)
    pos = getattr(ident, "position", None) if ident is not None else None
    if pos is None:
        pos = getattr(player, "position", "")
    return _pos_str(pos)


def is_goalie_pos(pos: str) -> bool:
    return pos == "G"


def _num(v: Any) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if f != f:  # NaN
        return None
    return f * 99.0 if 0.0 < f <= 1.5 else f


def _weighted(ratings: Mapping[str, Any], rows: Iterable[Row]) -> Optional[float]:
    tw = 0.0
    tv = 0.0
    for key, w in rows:
        v = _num(ratings.get(key))
        if v is None:
            continue
        tw += w
        tv += v * w
    return (tv / tw) if tw > 0 else None


_BREAKDOWN_MEMO: Dict[Any, Dict[str, Any]] = {}


def compute_chapter_breakdown(
    ratings: Mapping[str, Any],
    position: Any,
    *,
    overall: Optional[float] = None,
    potential: Optional[float] = None,
) -> Dict[str, Any]:
    """Chapters + the exact sub-ratings each one averages, for API and UI.

    Pure function of its inputs, so identical ratings are answered from a memo (the draft
    board alone asked twice per prospect, for ~2,400 prospects, on every rebuild)."""
    # Small memo (the same player is usually asked 2-3 times back to back); kept tiny
    # because each breakdown carries every sub-rating row.
    try:
        key = (tuple(ratings.items()), _pos_str(position))
        hit = _BREAKDOWN_MEMO.get(key)
    except Exception:
        key, hit = None, None
    if hit is None:
        hit = _compute_chapter_breakdown(ratings, position)
        if key is not None:
            if len(_BREAKDOWN_MEMO) >= 256:
                _BREAKDOWN_MEMO.clear()
            _BREAKDOWN_MEMO[key] = hit
    chapters = dict(hit["chapters"])
    if overall is not None and overall > 0:
        chapters["overall"] = int(round(overall))
    if potential is not None and potential > 0:
        chapters["potential"] = int(round(potential))
    return {**hit, "chapters": chapters}


_CHAPTER_PLANS: Dict[bool, Any] = {}


def _chapter_plan(goalie: bool) -> Any:
    """Chapter rows with labels resolved once: (chapter, all rows, [(title, rows, labelled rows)])."""
    plan = _CHAPTER_PLANS.get(goalie)
    if plan is None:
        plan = []
        for chap_id, sections in (GOALIE_CHAPTERS if goalie else SKATER_CHAPTERS).items():
            secs = [(title, rows, [(k, label_for(k), w) for k, w in rows]) for title, rows in sections]
            plan.append((chap_id, [r for _, rows in sections for r in rows], secs))
        panels = [("Athleticism", GOALIE_ATHLETIC_ROWS)] if goalie else []
        panels += [("Intangibles", INTANGIBLE_ROWS), ("Health", HEALTH_ROWS), ("Growth", GROWTH_ROWS)]
        plan = (plan, [(title, [(k, label_for(k)) for k in keys]) for title, keys in panels])
        _CHAPTER_PLANS[goalie] = plan
    return plan


def _weighted_nums(nums: Mapping[str, float], rows: Iterable[Row]) -> Optional[float]:
    """``_weighted`` over ratings already passed through ``_num``."""
    tw = 0.0
    tv = 0.0
    for key, w in rows:
        v = nums.get(key)
        if v is None:
            continue
        tw += w
        tv += v * w
    return (tv / tw) if tw > 0 else None


def _compute_chapter_breakdown(
    ratings: Mapping[str, Any],
    position: Any,
    *,
    overall: Optional[float] = None,
    potential: Optional[float] = None,
) -> Dict[str, Any]:
    pos = _pos_str(position)
    goalie = is_goalie_pos(pos)
    plan, panels = _chapter_plan(goalie)
    # Each sub-rating feeds several rows and averages: convert it once.
    nums: Dict[str, float] = {}
    for k, raw in ratings.items():
        v = _num(raw)
        if v is not None:
            nums[k] = v
    chapters: Dict[str, int] = {}
    sections_out: List[Dict[str, Any]] = []
    for chap_id, all_rows, sections in plan:
        sec_payload: List[Dict[str, Any]] = []
        if pos == "D":  # defencemen do not take draws
            sections = [(t, r, [x for x in lab if x[0] != FACEOFF_KEY]) for t, r, lab in sections]
        for title, rows, labelled in sections:
            sv = _weighted_nums(nums, rows)
            sec_payload.append({
                "title": title,
                "value": int(round(sv)) if sv is not None else None,
                "rows": [
                    {"id": k, "label": label, "v": int(round(nums[k])), "weight": w, **({} if w else {"apart": True})}
                    for k, label, w in labelled
                    if k in nums
                ],
            })
        cv = _weighted_nums(nums, all_rows)
        if cv is None:
            continue
        chapters[chap_id] = int(max(RATING_MIN, min(RATING_MAX, round(cv))))
        sections_out.append({"chapter": chap_id, "value": chapters[chap_id], "sections": sec_payload})
    if overall is not None and overall > 0:
        chapters["overall"] = int(round(overall))
    if potential is not None and potential > 0:
        chapters["potential"] = int(round(potential))

    extras = [
        {"title": title, "rows": [{"id": k, "label": label, "v": int(round(nums[k]))} for k, label in keys if k in nums]}
        for title, keys in panels
    ]
    return {
        "player_type": "goalie" if goalie else "skater",
        "chapters": chapters,
        "breakdown": sections_out,
        "extras": [e for e in extras if e["rows"]],
    }


def player_overall_display(player: Any) -> Optional[float]:
    try:
        from app.sim_engine.entities.player import display_rating, player_current_ovr_01

        return float(display_rating(player_current_ovr_01(player)))
    except Exception:
        return None


def player_potential_display(player: Any) -> Optional[float]:
    r = getattr(player, "ratings", None) or {}
    for src in (getattr(player, "potential", None), r.get("dev_potential")):
        v = _num(src)
        if v is not None and v > 0:
            return v
    return None


def compute_player_chapters(player: Any) -> Dict[str, Any]:
    ratings = getattr(player, "ratings", None) or {}
    pos = player_position(player)
    ovr = player_overall_display(player)
    pot = player_potential_display(player)
    # compute_chapter_breakdown memoizes identical inputs.
    return compute_chapter_breakdown(ratings, pos, overall=ovr, potential=pot)


# ---------------------------------------------------------------------------
# Skill-key helpers
# ---------------------------------------------------------------------------

_CATEGORY_MEMO: Dict[str, str] = {}


def _category(key: str) -> str:
    cat = _CATEGORY_MEMO.get(key)
    if cat is None:
        cat = _CATEGORY_MEMO[key] = _category_uncached(key)
    return cat


def _category_uncached(key: str) -> str:
    if key.startswith("off_"):
        return "off"
    if key.startswith("pm_"):
        return "pm"
    if key.startswith("pc_"):
        return "pc"
    if key.startswith("def_"):
        return "def"
    if key.startswith("skg_"):
        return "skg"
    if key.startswith("phy_"):
        return "phy"
    if key.startswith("iqm_"):
        return "iq"
    if key.startswith("g_"):
        return "g"
    return "other"


_SKILL_KEYS_MEMO: Dict[Any, Tuple[str, ...]] = {}


def skill_keys(ratings: Mapping[str, Any], position: Any) -> List[str]:
    """Keys that are talent for this position (growth, decline and OVR solving move only these)."""
    goalie = is_goalie_pos(_pos_str(position))
    # Players share a handful of rating key sets: work each one out once.
    memo_key = (tuple(ratings), goalie)
    held = _SKILL_KEYS_MEMO.get(memo_key)
    if held is not None:
        return list(held)
    out: List[str] = []
    for k in ratings.keys():
        if k in TRAIT_KEYS or k in CEILING_KEYS or k in META_KEYS or k == FACEOFF_KEY:
            continue
        cat = _category(k)
        if cat == "other":
            continue
        if goalie and cat in ("off", "pm", "pc", "def"):
            continue
        if not goalie and cat == "g":
            continue
        out.append(k)
    if len(_SKILL_KEYS_MEMO) >= 512:
        _SKILL_KEYS_MEMO.clear()
    _SKILL_KEYS_MEMO[memo_key] = tuple(out)
    return out


def is_trait_key(key: str) -> bool:
    return key in TRAIT_KEYS


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

#: Category offsets (points vs the player's talent level) per generation profile.
ARCH_SHAPES: Dict[str, Dict[str, float]] = {
    "sniper": {"off": 10, "pm": 1, "pc": 4, "def": -8, "skg": 3, "phy": -4, "iq": -1},
    "playmaker": {"off": 0, "pm": 10, "pc": 5, "def": -6, "skg": 2, "phy": -6, "iq": 3},
    "power_forward": {"off": 5, "pm": -2, "pc": 0, "def": -2, "skg": -3, "phy": 11, "iq": -3},
    "grinder": {"off": -8, "pm": -4, "pc": -5, "def": 7, "skg": 1, "phy": 9, "iq": 0},
    "two_way": {"off": 0, "pm": 1, "pc": -1, "def": 6, "skg": 1, "phy": 0, "iq": 2},
    "two_way_d": {"off": -2, "pm": 2, "pc": -1, "def": 5, "skg": 1, "phy": 1, "iq": 2},
    "defensive_d": {"off": -10, "pm": -4, "pc": -6, "def": 11, "skg": -1, "phy": 6, "iq": 2},
    "offensive_d": {"off": 5, "pm": 9, "pc": 4, "def": -5, "skg": 3, "phy": -4, "iq": -1},
    "enforcer_d": {"off": -11, "pm": -7, "pc": -8, "def": 4, "skg": -4, "phy": 14, "iq": -4},
}

GOALIE_SHAPES: Dict[str, Dict[str, float]] = {
    "butterfly_g": {"g_positioning": 6, "g_blocker": 4, "g_rebound_control_g": 5, "g_screen_tracking": 3,
                    "g_athleticism": -4, "g_lateral_movement": -2, "g_glove": 0, "g_stick_handling": -1},
    "hybrid_g": {"g_reflexes": 6, "g_athleticism": 6, "g_lateral_movement": 5, "g_glove": 3,
                 "g_positioning": -4, "g_rebound_control_g": -2, "g_blocker": -1},
    "balanced_g": {},
}

#: Sub-skill factors that move together inside a player (a hard shot is hard on every shot).
FACTOR_KEYS: Dict[str, Tuple[str, ...]] = {
    "shot_power": ("off_wrist_shot_power", "off_slap_shot_power", "off_one_timer"),
    "shot_touch": ("off_wrist_shot_accuracy", "off_slap_shot_accuracy", "off_puck_placement", "off_finishing", "off_deception"),
    "speed": ("skg_speed", "skg_acceleration", "skg_explosiveness", "skg_transition_speed", "skg_top_speed_control"),
    "edges": ("skg_agility", "skg_edge_work", "skg_pivot_speed", "skg_balance_skating"),
    "hands": ("pc_stickhandling", "pc_deking", "pc_tight_space_control", "pc_creativity_puck", "pc_hand_eye_coordination", "off_creativity"),
    "vision": ("pm_passing_vision", "pm_offensive_read", "pm_offensive_anticipation", "pm_playmaking_creativity", "iqm_game_sense"),
    "size": ("phy_strength", "phy_checking", "phy_physicality", "def_board_battles", "off_net_front_presence", "pc_puck_protection"),
    "engine": ("phy_stamina", "phy_endurance", "phy_recovery_rate", "def_backchecking_effort"),
    "d_reads": ("def_defensive_awareness", "def_defensive_reads", "def_defensive_iq", "def_gap_control", "def_body_positioning"),
}


def _clamp(v: float, lo: float = RATING_MIN, hi: float = RATING_MAX) -> float:
    return max(lo, min(hi, v))


def _all_attribute_keys() -> List[str]:
    from app.sim_engine.entities.player import ATTRIBUTE_KEYS

    keys = list(ATTRIBUTE_KEYS)
    for k in NEW_GOALIE_KEYS:
        if k not in keys:
            keys.append(k)
    return keys


def _ovr99(ratings: Mapping[str, Any], position: Any, archetype: Optional[str]) -> float:
    from app.sim_engine.entities.player import compute_ovr, normalize_rating

    return float(normalize_rating(compute_ovr(ratings, position, archetype))) * 99.0


def solve_to_ovr(
    ratings: Dict[str, float],
    position: Any,
    archetype: Optional[str],
    target99: float,
    *,
    keys: Optional[Sequence[str]] = None,
    rounds: int = 10,
) -> float:
    """Shift skill keys together until compute_ovr lands on target (keeps the shape)."""
    move = list(keys) if keys is not None else skill_keys(ratings, position)
    if not move:
        return _ovr99(ratings, position, archetype)
    cur = _ovr99(ratings, position, archetype)
    for _ in range(rounds):
        d = float(target99) - cur
        if abs(d) < 0.2:
            break
        for k in move:
            ratings[k] = _clamp(float(ratings.get(k, target99)) + d)
        cur = _ovr99(ratings, position, archetype)
    return cur


def _traits_for(rng: random.Random, talent: float, profile: str, goalie: bool) -> Dict[str, float]:
    """Character, health and intangibles: their own distributions, a faint link to talent."""
    link = 0.15 * (talent - 65.0)
    char = rng.gauss(0.0, 6.0)          # shared character factor
    clutch = rng.gauss(0.0, 7.0)        # shared big-moment factor
    health = rng.gauss(0.0, 7.0)        # shared durability factor
    out: Dict[str, float] = {}
    for k in ("per_leadership", "per_professionalism", "per_team_chemistry", "per_emotional_stability", "per_media_handling"):
        out[k] = 60.0 + link + char + rng.gauss(0.0, 9.0)
    out["dev_work_ethic"] = 62.0 + link + 0.8 * char + rng.gauss(0.0, 9.0)
    out["dev_coachability"] = 62.0 + 0.6 * char + rng.gauss(0.0, 9.0)
    out["dev_learning_ability"] = 62.0 + 0.3 * link + rng.gauss(0.0, 10.0)
    out["dev_growth_rate"] = 62.0 + rng.gauss(0.0, 10.0)
    out["st_dev_ceiling_modifier"] = 55.0 + rng.gauss(0.0, 11.0)
    out["iqm_discipline"] = 62.0 + 0.6 * char + rng.gauss(0.0, 10.0)
    for k in ("iqm_clutch_factor", "st_big_game_performance", "st_pressure_handling", "st_rivalry_performance"):
        out[k] = 60.0 + 0.5 * link + clutch + rng.gauss(0.0, 8.0)
    out["iqm_confidence"] = 60.0 + link + 0.5 * clutch + rng.gauss(0.0, 9.0)
    out["st_momentum_impact"] = 58.0 + 0.5 * link + rng.gauss(0.0, 10.0)
    out["st_consistency_variance"] = 60.0 + 0.4 * link + rng.gauss(0.0, 10.0)
    out["st_locker_room_impact"] = 0.5 * (out["per_leadership"] + out["per_team_chemistry"]) + rng.gauss(0.0, 5.0)
    out["st_fan_influence"] = 55.0 + 0.6 * link + rng.gauss(0.0, 11.0)
    aggr_off = {"power_forward": 12, "grinder": 12, "enforcer_d": 18, "defensive_d": 6,
                "sniper": -6, "playmaker": -8, "offensive_d": -5}.get(profile, 0)
    out["phy_aggression"] = (40.0 if goalie else 58.0) + aggr_off + rng.gauss(0.0, 10.0)
    out["phy_durability"] = 70.0 + health + rng.gauss(0.0, 6.0)
    out["phy_injury_resistance"] = 70.0 + health + rng.gauss(0.0, 6.0)
    out["st_injury_proneness_inv"] = 0.5 * (out["phy_durability"] + out["phy_injury_resistance"]) + rng.gauss(0.0, 3.0)
    # Higher = more likely to be suspended: aggressive and undisciplined.
    out["st_suspension_risk"] = (
        32.0 + 0.55 * (out["phy_aggression"] - 58.0) - 0.45 * (out["iqm_discipline"] - 62.0) + rng.gauss(0.0, 7.0)
    )
    return {k: round(_clamp(v, 25.0, 97.0)) for k, v in out.items()}


def generate_shaped_ratings(
    *,
    position: Any,
    target_ovr: float,
    rng: random.Random,
    profile: Optional[str] = None,
) -> Dict[str, Any]:
    """Player ratings with a real shape. ``target_ovr`` is 0..1 (as before)."""
    from app.sim_engine.entities.player import archetype_from_generation_profile

    target01 = max(0.30, min(0.99, float(target_ovr)))
    talent = target01 * 99.0
    pos_s = _pos_str(position)
    goalie = pos_s == "G"
    keys = _all_attribute_keys()

    if goalie:
        if profile not in GOALIE_SHAPES:
            profile = rng.choices(["balanced_g", "butterfly_g", "hybrid_g"], weights=[0.40, 0.32, 0.28], k=1)[0]
    elif pos_s == "D":
        if profile not in ("two_way_d", "defensive_d", "offensive_d", "enforcer_d"):
            profile = rng.choices(["two_way_d", "defensive_d", "offensive_d", "enforcer_d"], weights=[0.42, 0.28, 0.22, 0.08], k=1)[0]
    else:
        if profile not in ("two_way", "sniper", "playmaker", "power_forward", "grinder"):
            profile = rng.choices(["two_way", "sniper", "playmaker", "power_forward", "grinder"], weights=[0.34, 0.20, 0.22, 0.14, 0.10], k=1)[0]

    ratings: Dict[str, float] = {}
    traits = _traits_for(rng, talent, str(profile), goalie)

    if goalie:
        shape = GOALIE_SHAPES.get(str(profile), {})
        g_keys = [k for k in keys if k.startswith("g_")]
        tilt = {k: shape.get(k, 0.0) + rng.gauss(0.0, 3.0) for k in g_keys}
        best = sorted(g_keys, key=lambda k: -tilt[k])
        if best:
            tilt[best[0]] += rng.uniform(5.0, 9.0)
            tilt[best[-1]] -= rng.uniform(5.0, 9.0)
        for k in keys:
            if k in TRAIT_KEYS or k in CEILING_KEYS:
                continue
            cat = _category(k)
            if cat == "g":
                ratings[k] = talent + tilt[k] + rng.gauss(0.0, 2.5)
            elif cat == "skg":
                ratings[k] = talent - 3.0 + rng.gauss(0.0, 4.0)
            elif cat == "iq":
                ratings[k] = talent + rng.gauss(0.0, 4.0)
            elif cat == "phy":
                ratings[k] = talent - 3.0 + rng.gauss(0.0, 4.5)
            else:  # skater tools on a goalie: real but low
                ratings[k] = talent - 22.0 + rng.gauss(0.0, 5.0)
    else:
        shape = dict(ARCH_SHAPES.get(str(profile), {}))
        if pos_s == "D":
            shape["def"] = shape.get("def", 0) + 2
            shape["off"] = shape.get("off", 0) - 2
        cats = ("off", "pm", "pc", "def", "skg", "phy", "iq")
        tilt = {c: float(shape.get(c, 0.0)) + rng.gauss(0.0, 3.0) for c in cats}
        factors = {name: rng.gauss(0.0, 4.0) for name in FACTOR_KEYS}
        factor_of: Dict[str, float] = {}
        for name, fkeys in FACTOR_KEYS.items():
            for fk in fkeys:
                factor_of[fk] = factor_of.get(fk, 0.0) + factors[name]
        for k in keys:
            if k in TRAIT_KEYS or k in CEILING_KEYS:
                continue
            cat = _category(k)
            if cat == "g":
                ratings[k] = _clamp(talent - 25.0 + rng.gauss(0.0, 5.0), 25.0, 70.0)
                continue
            base = talent + tilt.get(cat, 0.0) + factor_of.get(k, 0.0) + rng.gauss(0.0, 3.6)
            ratings[k] = base
        # Signature tools in his two best categories, a weakness in his worst.
        ranked = sorted(cats, key=lambda c: -tilt[c])
        strong_keys = [k for k in ratings if _category(k) in ranked[:2] and k not in TRAIT_KEYS]
        weak_keys = [k for k in ratings if _category(k) == ranked[-1] and k not in TRAIT_KEYS]
        for k in rng.sample(strong_keys, min(2, len(strong_keys))):
            ratings[k] += rng.uniform(6.0, 11.0)
        for k in rng.sample(weak_keys, min(rng.choice((1, 2)), len(weak_keys))):
            ratings[k] -= rng.uniform(6.0, 11.0)

    for k, v in traits.items():
        ratings[k] = v
    for k in ratings:
        ratings[k] = _clamp(float(ratings[k]))

    ratings[FACEOFF_KEY] = faceoff_rating(pos_s, talent, rng)
    archetype = archetype_from_generation_profile(str(profile), position) if profile else None
    move = skill_keys(ratings, position)
    solve_to_ovr(ratings, position, archetype, talent, keys=move)
    if not goalie:
        soften_ceiling(ratings, pos_s)
        solve_to_ovr(ratings, position, archetype, talent, keys=move, rounds=4)

    pot = _clamp(talent + rng.randint(0, 6))
    ratings["dev_potential"] = pot
    ratings["dev_ceiling"] = _clamp(pot + rng.randint(0, 4))
    out: Dict[str, Any] = {k: int(round(_clamp(float(v)))) for k, v in ratings.items()}
    out["_generated_profile"] = profile
    return out


# ---------------------------------------------------------------------------
# Growth / decline that changes the shape the way hockey players change
# ---------------------------------------------------------------------------

_GROW_BY_AGE = (
    (21, {"skg": 1.25, "pc": 1.25, "off": 1.2, "pm": 1.15, "def": 0.9, "phy": 1.35, "iq": 0.95, "g": 1.15}),
    (25, {"skg": 1.05, "pc": 1.1, "off": 1.1, "pm": 1.1, "def": 1.05, "phy": 1.1, "iq": 1.1, "g": 1.1}),
    (29, {"skg": 0.8, "pc": 1.0, "off": 1.0, "pm": 1.05, "def": 1.1, "phy": 0.9, "iq": 1.25, "g": 1.0}),
    (99, {"skg": 0.5, "pc": 0.9, "off": 0.9, "pm": 1.1, "def": 1.1, "phy": 0.6, "iq": 1.35, "g": 0.9}),
)
_DECLINE_BY_AGE = (
    (27, {"skg": 1.0, "pc": 1.0, "off": 1.0, "pm": 1.0, "def": 1.0, "phy": 1.0, "iq": 0.8, "g": 1.0}),
    (31, {"skg": 1.35, "pc": 0.9, "off": 1.0, "pm": 0.8, "def": 0.95, "phy": 1.25, "iq": 0.5, "g": 1.1}),
    (99, {"skg": 1.6, "pc": 0.9, "off": 1.0, "pm": 0.7, "def": 0.9, "phy": 1.5, "iq": 0.35, "g": 1.2}),
)


def _age_of(player: Any) -> int:
    ident = getattr(player, "identity", None)
    try:
        return int(getattr(ident, "age", None) or getattr(player, "age", 25) or 25)
    except (TypeError, ValueError):
        return 25


def _table(rows, age: int) -> Dict[str, float]:
    for limit, table in rows:
        if age <= limit:
            return table
    return rows[-1][1]


def apply_ovr_delta(player: Any, delta_ovr: float, *, seed: Any = None) -> None:
    """Move a player's skill keys by about ``delta_ovr`` OVR points, shaped by age.

    Young players grow skating, hands and strength; veterans keep or grow their
    hockey sense while their legs and body decline. Strengths grow a little faster.
    Traits and potential keys never move. Stochastic rounding keeps small steps real.
    """
    ratings = getattr(player, "ratings", None)
    if not isinstance(ratings, dict) or not ratings or abs(delta_ovr) < 1e-6:
        return
    pos = player_position(player)
    keys = skill_keys(ratings, pos)
    if not keys:
        return
    age = _age_of(player)
    table = _table(_GROW_BY_AGE if delta_ovr > 0 else _DECLINE_BY_AGE, age)
    rng = random.Random(str(seed) if seed is not None else f"{getattr(player, 'id', '')}|{delta_ovr:.4f}")

    cat_vals: Dict[str, List[float]] = {}
    for k in keys:
        v = _num(ratings.get(k))
        if v is not None:
            cat_vals.setdefault(_category(k), []).append(v)
    cat_mean = {c: sum(v) / len(v) for c, v in cat_vals.items() if v}
    ranked = sorted(cat_mean, key=lambda c: -cat_mean[c])
    strengths = set(ranked[:2])

    weights: Dict[str, float] = {}
    for k in keys:
        cat = _category(k)
        w = table.get(cat, 1.0)
        if delta_ovr > 0 and cat in strengths:
            w *= 1.15
        w *= rng.uniform(0.55, 1.45)
        weights[k] = max(0.05, w)
    mean_w = sum(weights.values()) / len(weights)
    for k in keys:
        v = _num(ratings.get(k))
        if v is None:
            continue
        step = delta_ovr * weights[k] / mean_w
        whole = math.floor(step)
        frac = step - whole
        if rng.random() < frac:
            whole += 1
        ratings[k] = int(_clamp(round(v) + whole))
    if pos not in ("D", "G"):  # draws improve with the player, slower than the rest, and hardly fade
        v = _num(ratings.get(FACEOFF_KEY))
        if v is not None:
            step = delta_ovr * (0.5 if delta_ovr > 0 else 0.25)
            ratings[FACEOFF_KEY] = int(_clamp(round(v) + math.floor(step) + (rng.random() < step - math.floor(step))))
    inval = getattr(player, "_invalidate_ovr_memo", None)
    if callable(inval):
        inval()


# ---------------------------------------------------------------------------
# Aligning ratings to designed chapters (dynasty ratings import)
# ---------------------------------------------------------------------------

def align_ratings_to_chapters(player: Any, targets: Mapping[str, Any], *, rounds: int = 6) -> None:
    """Shift each chapter's rows so the computed chapter equals the designed one."""
    ratings = getattr(player, "ratings", None)
    if not isinstance(ratings, dict):
        return
    pos = player_position(player)
    spec = GOALIE_CHAPTERS if is_goalie_pos(pos) else SKATER_CHAPTERS
    for _ in range(rounds):
        moved = False
        for chap_id, sections in spec.items():
            want = _num(targets.get(chap_id))
            if want is None or want <= 0:
                continue
            rows = [r for _, sec in sections for r in sec]
            cur = _weighted(ratings, rows)
            if cur is None:
                continue
            d = want - cur
            if abs(d) < 0.5:
                continue
            for k, w in rows:
                v = _num(ratings.get(k))
                if v is not None and w > 0:
                    ratings[k] = int(_clamp(round(v + d)))
            moved = True
        if not moved:
            break
    inval = getattr(player, "_invalidate_ovr_memo", None)
    if callable(inval):
        inval()


# ---------------------------------------------------------------------------
# What the numbers under a headline rating say about this player
# ---------------------------------------------------------------------------

def faceoff_rating(pos: str, talent: float, rng: random.Random, pct: Optional[float] = None) -> float:
    """Draws are a trade of their own: centres take them, wingers fill in, defencemen never do.

    ``pct`` is the player's real win rate (0..1), when it is known.
    """
    pos = _pos_str(pos)
    if pos == "G":
        return round(_clamp(rng.gauss(26.0, 3.0), 20.0, 35.0))
    if pos == "D":
        return round(_clamp(rng.gauss(32.0, 4.0), 22.0, 44.0))
    if pos == "C":
        if pct:
            return round(_clamp(73.0 + (float(pct) - 0.49) * 215.0 + rng.gauss(0.0, 1.5), 48.0, 96.0))
        return round(_clamp(68.0 + 0.30 * (talent - 72.0) + rng.gauss(0.0, 7.5), 45.0, 94.0))
    if pct:
        return round(_clamp(50.0 + (float(pct) - 0.42) * 45.0 + rng.gauss(0.0, 3.0), 36.0, 68.0))
    return round(_clamp(49.0 + rng.gauss(0.0, 6.0), 34.0, 66.0))


#: Average and spread of real per-game numbers (NHL 2025-26, 30+ games): forwards, defencemen.
_REAL_NORMS: Dict[str, Tuple[Tuple[float, float], Tuple[float, float]]] = {
    "shots": ((1.74, 0.72), (1.29, 0.56)), "finish": ((0.118, 0.027), (0.077, 0.017)),
    "assists": ((0.31, 0.19), (0.27, 0.17)), "goal_share": ((0.41, 0.08), (0.27, 0.073)),
    "pp": ((0.125, 0.13), (0.062, 0.10)), "sh": ((0.010, 0.017), (0.007, 0.011)),
    "pim": ((0.46, 0.30), (0.546, 0.33)), "toi": ((15.5, 3.1), (19.5, 3.3)),
}

#: What each real number moves, in rating points per standard deviation. "size" is weight for the position.
_REAL_TILT: Dict[str, Dict[str, float]] = {
    "finish": {"off_finishing": 4.5, "off_wrist_shot_accuracy": 4.0, "off_puck_placement": 3.5, "off_shot_iq": 2.0,
               "off_deception": 2.0, "off_slap_shot_accuracy": 2.0},
    "shots": {"off_wrist_shot_power": 3.0, "off_slap_shot_power": 3.0, "off_shooting_under_pressure": 2.0, "off_shot_iq": 1.5},
    "goal_share": {"off_finishing": 2.0, "off_one_timer": 2.0, "off_puck_placement": 1.0, "pm_passing_vision": -3.0,
                   "pm_passing_accuracy": -2.5, "pm_assist_instinct": -3.0, "pm_playmaking_creativity": -2.5,
                   "pm_puck_distribution": -2.0, "pm_give_and_go": -1.5},
    "assists": {"pm_passing_vision": 2.0, "pm_passing_accuracy": 2.0, "pm_assist_instinct": 2.0, "pm_offensive_read": 1.5},
    "pp": {"off_one_timer": 3.0, "pm_puck_distribution": 1.5, "pc_control_under_pressure": 1.5, "pc_stickhandling": 1.0},
    "sh": {"def_pk_awareness": 4.0, "def_interception_skill": 2.0, "def_backchecking_effort": 1.5},
    "toi": {"phy_stamina": 3.5, "phy_endurance": 3.5, "phy_recovery_rate": 1.5},
    "pim": {"phy_physicality": 2.0, "phy_checking": 2.0, "def_pressure_defense": 1.0, "def_defensive_consistency": -1.0},
    "size": {"phy_strength": 5.0, "phy_checking": 3.0, "phy_physicality": 3.0, "phy_balance": 2.0, "def_board_battles": 3.0,
             "def_shot_blocking": 1.5, "off_net_front_presence": 4.0, "off_tip_deflection": 1.5, "pc_puck_protection": 3.0,
             "off_slap_shot_power": 1.5, "skg_agility": -2.5, "skg_acceleration": -2.0, "skg_edge_work": -1.5,
             "skg_pivot_speed": -1.5, "skg_balance_skating": 2.0, "phy_stamina": -1.0},
}


def soften_ceiling(ratings: Dict[str, Any], pos: str, *, tilt: Optional[Mapping[str, float]] = None, keep: float = 1.0) -> None:
    """Re-lay the sub-ratings of every chapter around the chapter's own number, which does not change.

    A great player's strengths used to pile up on 99. The room above the chapter now shrinks towards 99,
    so only the very best at one thing get there. ``tilt`` adds real strengths, ``keep`` holds the old shape.
    """
    if is_goalie_pos(pos):
        return
    # A chapter mixes trades (shooting, passing, hands): each section moves around the chapter as one shape.
    for chap_id, sections in SKATER_CHAPTERS.items():
        rows = [(k, w) for _t, sec in sections for k, w in sec if w > 0 and k not in TRAIT_KEYS and _num(ratings.get(k)) is not None]
        mean = _weighted(ratings, rows)
        if mean is None or not rows:
            continue
        up = max(1.5, 0.74 * (99.5 - mean))
        dev = {k: (float(_num(ratings[k])) - mean) * keep + float((tilt or {}).get(k, 0.0)) for k, _w in rows}
        tw = sum(w for _k, w in rows)
        shift = -sum(dev[k] * w for k, w in rows) / tw
        for _ in range(12):
            out = {k: (up * math.tanh((d + shift) / up) if d + shift > 0 else 16.0 * math.tanh((d + shift) / 16.0)) for k, d in dev.items()}
            off = sum(out[k] * w for k, w in rows) / tw
            if abs(off) < 0.05:
                break
            shift -= off
        for k, _w in rows:
            ratings[k] = int(round(_clamp(mean + out[k])))


def real_tilt(pos: str, stats: Optional[Mapping[str, Any]], size: float = 0.0) -> Dict[str, float]:
    """Rating points per key from real per-game numbers (keys of ``_REAL_NORMS``) and size (standard deviations)."""
    d = 1 if pos == "D" else 0
    z = {"size": max(-2.2, min(2.2, size))}
    for name, norms in _REAL_NORMS.items():
        v = (stats or {}).get(name)
        if v is not None:
            m, sd = norms[d]
            z[name] = max(-2.2, min(2.5, (float(v) - m) / sd))
    out: Dict[str, float] = {}
    for name, val in z.items():
        for k, pts in _REAL_TILT[name].items():
            out[k] = out.get(k, 0.0) + pts * val
    return out


def playing_type(pos: str, stats: Optional[Mapping[str, Any]], chapters: Mapping[str, Any], size: float) -> str:
    """The kind of player his headline numbers and real scoring say he is (an ``ARCHETYPE_CATEGORY_MULT`` key)."""
    off, dfn, phy = (float(_num(chapters.get(k)) or 70.0) for k in ("offence", "defence", "physical"))
    if pos == "D":
        return "OFFENSIVE_D" if off >= dfn + 2 else "DEFENSIVE_D" if dfn >= off + 11 else "TWO_WAY"
    if off <= dfn - 5:
        return "GRINDER" if phy >= dfn - 2 or size > 0.9 else "TWO_WAY_F"
    share = float((stats or {}).get("goal_share") or 0.41)
    if phy >= off - 1 and size > 0.3:
        return "POWER_FORWARD"
    if off >= dfn + 4:
        return "SNIPER" if share >= 0.45 else "PLAYMAKER" if share <= 0.375 else "SNIPER" if off >= dfn + 12 and share > 0.41 else (
            "PLAYMAKER" if off >= dfn + 12 else "TWO_WAY_F")
    return "TWO_WAY_F"


def shape_subratings(player: Any, stats: Optional[Mapping[str, Any]] = None, designed: Optional[Mapping[str, Any]] = None) -> bool:
    """Make a player's sub-ratings describe him: same overall, same headline chapters, sensible parts.

    ``stats`` holds real per-game numbers (see ``_REAL_NORMS``) plus ``fo`` (faceoff win rate). Without them
    only his size, his draws and the pile-up at 99 are put right. ``designed`` holds the headline chapters the
    ratings file gives him: they are the starting point while he is still the player the file describes.
    """
    ratings = getattr(player, "ratings", None)
    if not isinstance(ratings, dict) or not ratings:
        return False
    pos = player_position(player)
    rng = random.Random(f"shape3|{getattr(player, 'id', '') or getattr(player, 'player_id', '')}")
    before = player_overall_display(player) or 60.0
    ratings[FACEOFF_KEY] = int(faceoff_rating(pos, before, rng, (stats or {}).get("fo")))
    if not is_goalie_pos(pos):
        ident = getattr(player, "identity", None)
        kg = _num(getattr(ident, "weight_kg", None)) or 0.0
        size = (kg - (93.4 if pos == "D" else 90.3)) / 7.0 if 60.0 < kg < 140.0 else 0.0
        if designed:
            align_ratings_to_chapters(player, {k: v for k, v in designed.items() if k in SKATER_CHAPTERS and k != "character"})
            player.archetype = playing_type(pos, stats, designed, size)
        soften_ceiling(ratings, pos, tilt=real_tilt(pos, stats, size), keep=0.55 if stats else 0.9)
        if stats and stats.get("pim") is not None:
            # Real penalty minutes say who plays on the edge.
            m, sd = _REAL_NORMS["pim"][1 if pos == "D" else 0]
            z = max(-1.6, min(3.0, (float(stats["pim"]) - m) / sd))
            ratings["phy_aggression"] = int(_clamp(58 + 9.5 * z + 3.0 * size + rng.gauss(0, 4), 25, 97))
            ratings["iqm_discipline"] = int(_clamp(70 - 9.0 * z + rng.gauss(0, 4), 28, 95))
            ratings["st_suspension_risk"] = int(_clamp(
                32 + 0.55 * (ratings["phy_aggression"] - 58) - 0.45 * (ratings["iqm_discipline"] - 62), 10, 95))
        target = _num(getattr(player, "overall", None))
        target = target if target and abs(target - before) <= 2.5 else before
        work = {k: float(v) for k, v in ratings.items() if isinstance(v, (int, float))}
        where = (getattr(ident, "position", None) or pos, getattr(player, "archetype", None), target)
        for _ in range(2):  # the shift to his overall may push strengths into the ceiling again
            solve_to_ovr(work, *where, rounds=8)
            soften_ceiling(work, pos)
        solve_to_ovr(work, *where, rounds=4)
        for k, v in work.items():
            ratings[k] = int(round(_clamp(v)))
    player._shape_v3 = "real" if stats else "own"
    inval = getattr(player, "_invalidate_ovr_memo", None)
    if callable(inval):
        inval()
    return True


# ---------------------------------------------------------------------------
# One-time reshape of an existing player (save migration)
# ---------------------------------------------------------------------------

_ARCH_TO_PROFILE = {
    "SNIPER": "sniper", "PLAYMAKER": "playmaker", "POWER_FORWARD": "power_forward", "GRINDER": "grinder",
    "TWO_WAY_F": "two_way", "TWO_WAY": "two_way_d", "DEFENSIVE_D": "defensive_d", "OFFENSIVE_D": "offensive_d",
    "BUTTERFLY_G": "butterfly_g", "HYBRID_G": "hybrid_g", "BALANCED_G": "balanced_g",
}


def skill_spread(ratings: Mapping[str, Any], position: Any) -> float:
    vals = [v for v in (_num(ratings.get(k)) for k in skill_keys(ratings, position)) if v is not None]
    if len(vals) < 5:
        return 99.0
    m = sum(vals) / len(vals)
    return math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals))


def reshape_player(player: Any, *, target99: Optional[float] = None, force: bool = False) -> bool:
    """Give a flat (talent-clone) player a real shape at the same OVR. Seeded per player."""
    ratings = getattr(player, "ratings", None)
    if not isinstance(ratings, dict) or not ratings:
        return False
    pos = player_position(player)
    for mk in META_KEYS:
        if mk in ratings:
            ratings.pop(mk, None)
    # Goalie skill keys sit closer together by design; old flat goalies were ~3.
    flat_cut = 4.0 if is_goalie_pos(pos) else 5.0
    if not force and skill_spread(ratings, pos) >= flat_cut:
        # Already shaped (dynasty import or v2 generated): only fill new goalie tools.
        _fill_new_goalie_keys(ratings, pos, player)
        return False
    before99 = player_overall_display(player)
    if target99 is None:
        target99 = before99 or 60.0
    pid = str(getattr(player, "id", "") or getattr(player, "player_id", "") or id(player))
    rng = random.Random(f"ratings_v2|{pid}")
    arch = str(getattr(player, "archetype", "") or "").upper()
    profile = str(getattr(player, "_generated_profile", "") or "") or _ARCH_TO_PROFILE.get(arch)
    from app.sim_engine.entities.player import Position  # noqa: F401  (position objects stay as-is)

    position_obj = getattr(getattr(player, "identity", None), "position", None) or pos
    fresh = generate_shaped_ratings(position=position_obj, target_ovr=float(target99) / 99.0, rng=rng, profile=profile)
    fresh.pop("_generated_profile", None)
    keep = {k: ratings[k] for k in CEILING_KEYS if k in ratings}
    ratings.clear()
    ratings.update(fresh)
    ratings.update(keep)
    work = {k: float(v) for k, v in ratings.items() if isinstance(v, (int, float))}
    solve_to_ovr(work, position_obj, getattr(player, "archetype", None), float(target99))
    for k, v in work.items():
        ratings[k] = int(round(_clamp(v)))
    inval = getattr(player, "_invalidate_ovr_memo", None)
    if callable(inval):
        inval()
    # A deliberate OVR move (minor-league re-spread) is not "season growth": slide the
    # season anchors with it so in-season development does not pull him back.
    if before99 is not None:
        shift = int(round(float(target99) - float(before99)))
        if shift:
            for attr in ("season_start_ovr", "_season_start_ovr", "_dev_realization_base_ovr", "_storyline_ovr_baseline"):
                val = getattr(player, attr, None)
                if isinstance(val, (int, float)):
                    try:
                        setattr(player, attr, type(val)(val + shift))
                    except Exception:
                        pass
    return True


def _fill_new_goalie_keys(ratings: Dict[str, Any], pos: str, player: Any) -> None:
    missing = [k for k in NEW_GOALIE_KEYS if k not in ratings]
    if not missing:
        return
    pid = str(getattr(player, "id", "") or id(player))
    rng = random.Random(f"ratings_v2_gk|{pid}")
    if is_goalie_pos(pos):
        base = {
            "g_glove": _num(ratings.get("g_reflexes")),
            "g_blocker": _num(ratings.get("g_positioning")),
            "g_stick_handling": _num(ratings.get("g_rebound_control_g")),
            "g_lateral_movement": _num(ratings.get("g_athleticism")),
            "g_screen_tracking": _num(ratings.get("g_positioning")),
            "g_consistency": _num(ratings.get("iqm_consistency")),
        }
        for k in missing:
            b = base.get(k) or 60.0
            ratings[k] = int(round(_clamp(b + rng.gauss(0.0, 4.0))))
    else:
        for k in missing:
            ratings[k] = int(round(_clamp(30.0 + rng.gauss(0.0, 5.0), 25.0, 70.0)))
