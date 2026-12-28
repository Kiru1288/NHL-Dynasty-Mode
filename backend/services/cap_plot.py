"""The cap-dump plot: a dark-comedy way to get a bad contract off your books.

You plan it in six choices (motive cover, accomplice, method, alibi, prep time, covering your
tracks). Every choice trades success against suspicion. Then it either works (he "dies in an
accident", the cap hit is gone, and a police inquiry starts) or it fails (he survives, knows
something is off, and suspicion jumps). Investigations resolve over the next weeks; a fixer can
come back months later with a blackmail demand. If you're caught the GM is arrested and the save
is over: every sim refuses to run and you start a new franchise.

Methods are cartoon set-pieces, not instructions. State: ``session.cap_plot``.
"""

from __future__ import annotations

import hashlib
import random
from typing import Any, Dict, List, Optional
import logging as _logging_swallow

_log = _logging_swallow.getLogger(__name__)

# stage -> [(id, label, blurb, success_mod, suspicion_mod)]
STAGES: Dict[str, List[tuple]] = {
    "cover": [
        ("praise", "Praise him to the press", "\"He's the heart of this team.\" Nobody suspects a fan.", 0.0, -0.10),
        ("silent", "Say nothing", "Keep your head down.", 0.0, 0.0),
        ("rumours", "Float trade rumours first", "Everyone now knows you wanted him gone.", 0.0, 0.14),
    ],
    "accomplice": [
        ("solo", "Do it yourself", "No witnesses. Also no expertise.", -0.12, -0.04),
        ("fixer", "Hire a 'fixer' from a burner number", "Professional. Expensive. Remembers everything.", 0.15, 0.06),
        ("equipment", "Recruit the disgruntled equipment manager", "Cheap, eager, talks to everyone at the bar.", 0.04, 0.12),
    ],
    "method": [
        ("zamboni", "A tragic Zamboni 'malfunction'", "Ice-resurfacing accidents happen. Rarely. Very rarely.", 0.05, 0.08),
        ("bowling", "Team bowling night 'accident'", "Plenty of witnesses, all of them distracted.", -0.05, -0.02),
        ("charter", "Book him on the sketchiest charter flight in the league", "Pilot has 'mostly' passed his checks.", 0.10, 0.05),
        ("motorcycle", "Gift him the world's most dangerous motorcycle", "With a bow on it. And a card signed by you.", 0.02, 0.10),
        ("mascot", "Let the mascot handle it", "Nobody looks under the costume.", -0.15, -0.08),
    ],
    "alibi": [
        ("tv", "Live on TV at the All-Star / board meeting", "Rock-solid. Millions of witnesses.", 0.0, -0.12),
        ("road", "On the road with the team", "Thirty people saw you at the hotel. Probably.", 0.0, -0.05),
        ("home", "Home alone watching film", "Just you and your thoughts. And no alibi.", 0.0, 0.10),
    ],
    "prep": [
        ("rush", "Tonight", "No time to think, no time to slip up. Or to plan.", -0.08, 0.08),
        ("week", "A week of prep", "Measure twice.", 0.04, -0.03),
        ("month", "A month of prep", "Meticulous, but every day is a day someone could talk.", 0.08, -0.06),
    ],
    "tracks": [
        ("burner", "Burner phones, cash only, wipe everything", "Careful people get caught less.", 0.0, -0.10),
        ("bribe", "Pay off the arena security guy", "He seems trustworthy. He said so.", 0.0, -0.04),
        ("none", "Don't bother", "What could go wrong?", 0.0, 0.15),
    ],
}
STAGE_TITLE = {"cover": "Motive cover", "accomplice": "Accomplice", "method": "The 'accident'", "alibi": "Alibi", "prep": "Prep time", "tracks": "Cover your tracks"}
DETECTIVES = ["Det. Sgt. Margot Lavoie", "Inspector Ray Kowalchuk", "Det. Dana Whitlock", "Det. Lt. Marcus Okafor", "Inspector Elise Brunet"]


def _rng(*parts: Any) -> random.Random:
    return random.Random(int(hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()[:12], 16))


def _state(session: Any) -> Dict[str, Any]:
    st = getattr(session, "cap_plot", None)
    if not isinstance(st, dict):
        st = {}
        session.cap_plot = st
    st.setdefault("history", [])
    return st


def _ce():
    from services import contract_economy as ce

    return ce


def _user_team(session: Any) -> Any:
    tid = str(getattr(session, "user_team_id", "") or "")
    tm = (getattr(session, "team_by_id", None) or {}).get(tid)
    if tm is not None:
        return tm
    league = getattr(getattr(session, "sim", None), "league", None)
    for t in list(getattr(league, "teams", None) or []):
        if str(getattr(t, "team_id", "")) == tid:
            return t
    return None


def _find(session: Any, pid: str):
    team = _user_team(session)
    for attr in ("roster", "ahl_roster", "injured_reserve"):
        for p in list(getattr(team, attr, None) or []):
            if str(_ce()._player_id(p)) == str(pid):
                return p, team
    return None, team


def _cap_hit(p: Any) -> float:
    c = getattr(p, "contract", None)
    for k in ("cap_hit_m", "aav_m", "cap_hit", "aav"):
        v = c.get(k) if isinstance(c, dict) else getattr(c, k, None)
        try:
            if v is not None and float(v) > 0:
                f = float(v)
                return f / 1e6 if f > 1000 else f
        except (TypeError, ValueError):
            continue
    return 0.0


def _years_left(p: Any) -> int:
    try:
        return int(_ce()._contract_years_remaining(p) or 0)
    except Exception:
        return 0


def is_game_over(session: Any) -> bool:
    st = getattr(session, "cap_plot", None)
    return bool(isinstance(st, dict) and st.get("game_over"))


def game_over_payload(session: Any) -> Optional[Dict[str, Any]]:
    st = getattr(session, "cap_plot", None)
    if not (isinstance(st, dict) and st.get("game_over")):
        return None
    return dict(st.get("game_over"))


def _motive(session: Any, p: Any) -> float:
    """How obvious a motive you have: big money, long term, under-performing."""
    hit, yrs = _cap_hit(p), _years_left(p)
    try:
        ovr = float(_ce()._player_ovr(p))
    except Exception:
        ovr = 75.0
    value_gap = max(0.0, hit - max(0.8, (ovr - 62) * 0.38))  # $M he's overpaid
    return max(0.0, min(0.30, value_gap * 0.025 + yrs * 0.012))


def options(session: Any, player_id: str, mode: str = "") -> Dict[str, Any]:
    if mode == "frame":
        return frame_options(session, player_id)
    if is_game_over(session):
        return {"ok": False, "game_over": game_over_payload(session)}
    p, _team = _find(session, player_id)
    if p is None:
        return {"ok": False, "reason": "He has to be on your roster."}
    st = _state(session)
    blocked = ""
    if st.get("active"):
        blocked = "There's already an open police inquiry. Lie low."
    elif _cap_hit(p) < 0.9:
        blocked = "His cap hit is too small to be worth the risk."
    elif _years_left(p) < 1:
        blocked = "His deal is about to expire anyway."
    last = int(st.get("last_season") or -99)
    if not blocked and int(getattr(session, "season_calendar_year", 0) or 0) - last < 3:
        blocked = "Too soon after the last 'accident'. People would notice a pattern."
    return {
        "ok": True, "player_id": str(player_id), "player_name": str(_ce()._player_name(p)), "cap_hit_m": round(_cap_hit(p), 2),
        "years_left": _years_left(p), "motive": round(_motive(session, p), 3), "blocked": blocked,
        "base_success": 0.62, "base_suspicion": 0.24, "min_suspicion": 0.14, "mode": "plot",
        "combos": [{"when": {"accomplice": "fixer", "tracks": "burner"}, "suspicion": -0.04},
                   {"when": {"accomplice": "equipment", "tracks": "none"}, "suspicion": 0.10},
                   {"when": {"cover": "rumours", "alibi": "home"}, "suspicion": 0.08}],
        "stages": [{"id": k, "title": STAGE_TITLE[k], "options": [{"id": o[0], "label": o[1], "blurb": o[2], "success": o[3], "suspicion": o[4]} for o in v]}
                   for k, v in STAGES.items()],
        "investigation": _investigation_view(session),
    }


def _score(session: Any, p: Any, plan: Dict[str, str]) -> Dict[str, float]:
    succ, susp = 0.62, 0.24 + _motive(session, p)
    for stage, opts in STAGES.items():
        o = next((x for x in opts if x[0] == plan.get(stage)), None)
        if o is None:
            raise ValueError(f"Pick an option for {STAGE_TITLE[stage]}")
        succ += o[3]
        susp += o[4]
    # Combos: a fixer with a burner is cleaner; an equipment manager with no cover-up is a disaster.
    if plan.get("accomplice") == "fixer" and plan.get("tracks") == "burner":
        susp -= 0.04
    if plan.get("accomplice") == "equipment" and plan.get("tracks") == "none":
        susp += 0.10
    if plan.get("cover") == "rumours" and plan.get("alibi") == "home":
        susp += 0.08
    # Even a perfect plan leaves a trail: never better than a 1-in-7 chance of being caught.
    try:
        from app.sim_engine.tuning.command_knobs import knob

        _heat = max(0.0, float(knob("plot_heat", 1.0)))
    except Exception:
        _heat = 1.0
    susp *= _heat
    # Default still leaves a trail. Heat at zero means nobody is looking.
    _susp_floor = 0.14 if _heat >= 0.5 else 0.14 * _heat
    return {"success": max(0.15, min(0.92, succ)), "suspicion": max(_susp_floor, min(0.95, susp))}


def execute(session: Any, player_id: str, plan: Dict[str, str], confirm: bool = False, mode: str = "") -> Dict[str, Any]:
    if mode == "frame":
        return frame_execute(session, player_id, plan, confirm)
    if is_game_over(session):
        return {"ok": False, "game_over": game_over_payload(session)}
    opts = options(session, player_id)
    if not opts.get("ok"):
        return opts
    if opts.get("blocked"):
        return {"ok": False, "reason": opts["blocked"]}
    if not confirm:
        return {"ok": False, "reason": "Confirm you really want to go through with this."}
    p, team = _find(session, player_id)
    sc = _score(session, p, plan)
    st = _state(session)
    # What the result screen shows: the plan as chosen, the odds you ran, the money.
    recap = []
    for stage in opts.get("stages") or []:
        pick = next((o for o in stage.get("options") or [] if o.get("id") == plan.get(stage.get("id"))), None)
        if pick:
            recap.append({"stage": stage.get("title"), "choice": pick.get("label"), "blurb": pick.get("blurb")})
    hit_before = round(_cap_hit(p), 2)
    years_before = _years_left(p)
    team_name = str(getattr(team, "name", "") or "")
    cur = int(getattr(session, "calendar_cursor", 0) or 0)
    season = int(getattr(session, "season_calendar_year", 0) or 0)
    r = _rng("plot", getattr(session, "session_id", ""), player_id, cur)
    name = str(_ce()._player_name(p))
    st["last_season"] = season
    entry = {"player_id": str(player_id), "name": name, "plan": dict(plan), "success_chance": round(sc["success"], 3),
             "suspicion": round(sc["suspicion"], 3), "season": season, "cursor": cur}
    if r.random() > sc["success"]:
        # He survives. And he's not stupid.
        susp = min(0.95, sc["suspicion"] + 0.25)
        entry.update({"outcome": "survived", "suspicion": round(susp, 3)})
        st["history"].append(entry)
        st["active"] = {"player_id": str(player_id), "name": name, "suspicion": susp, "start": cur, "resolve": cur + r.randint(6, 18),
                        "detective": r.choice(DETECTIVES), "kind": "attempt", "plan": dict(plan)}
        try:
            from services.trade_demand_engine import open_trade_demand

            open_trade_demand(session, p, team, reason="management", calendar_idx=cur, force_formal=True)
        except Exception:
            _log.debug("plot trade demand failed", exc_info=True)
        _story(session, f"Bizarre near-miss for {name}", f"{name} walked away from what police are calling a 'highly unusual' incident. He's asked for a trade.", heat=80)
        session._sim_hard_stop = {"reason": "cap_plot"}
        return {"ok": True, "outcome": "survived", "message": f"It didn't work. {name} survived, he's spooked, and police are asking questions.",
                "investigation": _investigation_view(session), "player_name": name, "team_name": team_name, "plan_recap": recap,
                "odds": {"success_pct": int(round(sc["success"] * 100)), "caught_pct": int(round(sc["suspicion"] * 100))},
                "cap_hit_m": hit_before, "years_left": years_before,
                "fallout": [f"{name} has formally demanded a trade.", "Suspicion jumped 25 points after the failed attempt.",
                            "The sim stops here so you can deal with it."]}
    cause = {"zamboni": "an off-ice training accident", "bowling": "an off-ice training accident", "charter": "a private plane crash",
             "motorcycle": "a motorcycle accident", "mascot": "a sudden illness"}.get(plan.get("method"), "a sudden illness")
    _kill(session, p, team, cause)
    entry["outcome"] = "done"
    st["history"].append(entry)
    st["active"] = {"player_id": str(player_id), "name": name, "suspicion": sc["suspicion"], "start": cur, "resolve": cur + r.randint(8, 26),
                    "detective": r.choice(DETECTIVES), "kind": "death", "plan": dict(plan)}
    if plan.get("accomplice") == "fixer" or plan.get("accomplice") == "equipment":
        st["blackmail_due"] = cur + r.randint(50, 120)
        st["blackmailer"] = "the fixer" if plan.get("accomplice") == "fixer" else "the equipment manager"
    fallout = [f"{name} is gone: {cause}. The league has announced it.", "His contract is terminated and off your cap."]
    blackmailer = st.get("blackmailer") if plan.get("accomplice") in ("fixer", "equipment") else ""
    if blackmailer:
        fallout.append(f"Loose end: {blackmailer} knows. Expect a call in a few months.")
    return {"ok": True, "outcome": "done", "message": f"It's done. {name}'s cap hit is off your books. Now the police have questions.",
            "cap_freed_m": hit_before, "cap_freed_total_m": round(hit_before * max(1, years_before), 2), "years_left": years_before,
            "investigation": _investigation_view(session), "player_name": name, "team_name": team_name, "cause": cause,
            "plan_recap": recap, "odds": {"success_pct": int(round(sc["success"] * 100)), "caught_pct": int(round(sc["suspicion"] * 100))},
            "blackmailer": blackmailer or "", "fallout": fallout}


def _kill(session: Any, p: Any, team: Any, cause: str) -> None:
    pid = str(_ce()._player_id(p))
    fields: Dict[str, Any] = {}
    hit = _cap_hit(p)
    try:
        from services.player_mourning import on_player_death, popup_fields

        fields = popup_fields(on_player_death(session, p, team, cause, suspicious=True, source="plot"))
    except Exception:
        _log.debug("mourning failed", exc_info=True)
    try:
        from app.sim_engine.trades.trade_executor import _purge_player_id_from_team_lists

        _purge_player_id_from_team_lists(team, pid)
    except Exception:
        for attr in ("roster", "ahl_roster", "injured_reserve"):
            setattr(team, attr, [x for x in list(getattr(team, attr, None) or []) if x is not p])
    try:
        p.retired = True
        p.deceased = True
        p.death_cause = cause
        p.active_roster = False
        p.contract = {"years_remaining": 0, "aav_m": 0.0, "cap_hit_m": 0.0, "terminated": "deceased"}
    except Exception:
        pass
    try:
        from services.contract_economy import sync_team_cap_fields

        sync_team_cap_fields(team, getattr(getattr(session, "sim", None), "league", None))
    except Exception:
        _log.debug("cap sync failed", exc_info=True)
    try:
        from services.franchise_sim import _append_showcase_popup, invalidate_session_payload_caches

        name = str(_ce()._player_name(p))
        from services.player_mourning import queue_obituary_popup

        queue_obituary_popup(session, {"player_id": pid, "name": name}, None, extra={
            "kind": "player_death", "theme": "obituary", "source_label": "League announcement",
            "headline": f"{name} has died", "summary": fields.get("cause_story") or f"{name} has died.",
            "player_name": name, "player_id": pid, "cause": cause, "team_name": str(getattr(team, "name", "") or ""),
            "is_user_team": True, "interrupt_sim": True, "cap_freed_m": round(hit, 2), **fields,
        })
        invalidate_session_payload_caches(session, "cap_plot")
    except Exception:
        _log.debug("popup failed", exc_info=True)


def _story(session: Any, headline: str, summary: str, heat: int = 70) -> None:
    try:
        from app.sim_engine.franchise.state import _record_storyline

        _record_storyline(session, {"headline": headline, "summary": summary, "team_id": str(getattr(session, "user_team_id", "") or ""),
                                    "category": "major_news", "type": "investigation", "priority": "HIGH", "heat": heat})
    except Exception:
        _log.debug("story failed", exc_info=True)


def _investigation_view(session: Any) -> Optional[Dict[str, Any]]:
    st = getattr(session, "cap_plot", None) or {}
    a = st.get("active") if isinstance(st, dict) else None
    if not a:
        return None
    cur = int(getattr(session, "calendar_cursor", 0) or 0)
    total = max(1, int(a["resolve"]) - int(a["start"]))
    return {"player": a["name"], "detective": a["detective"], "heat_pct": int(round(float(a["suspicion"]) * 100)),
            "days_to_verdict": max(0, int(a["resolve"]) - cur),
            "progress_pct": int(max(0, min(100, (cur - int(a["start"])) / total * 100))), "kind": a["kind"]}


def _arrest(session: Any, why: str) -> None:
    st = _state(session)
    a = st.get("active") or {}
    st["game_over"] = {
        "headline": "GM arrested",
        "summary": f"{a.get('detective', 'Detectives')} arrested you this morning. {why} The league has stripped the franchise from you. This save is over.",
        "player": a.get("name"), "season": int(getattr(session, "season_calendar_year", 0) or 0),
    }
    st["active"] = None
    session._sim_hard_stop = {"reason": "game_over"}
    _story(session, "GM arrested in connection with player's death", st["game_over"]["summary"], heat=100)
    try:
        from services.franchise_sim import _append_showcase_popup, invalidate_session_payload_caches

        _append_showcase_popup(session, "cap_plot_game_over", {"kind": "breaking_news", "headline": "GM ARRESTED", "summary": st["game_over"]["summary"],
                                                              "source_label": "Breaking news", "interrupt_sim": True, "game_over": True})
        invalidate_session_payload_caches(session, "cap_plot")
    except Exception:
        pass


def daily_tick(session: Any) -> None:
    st = getattr(session, "cap_plot", None)
    if isinstance(st, dict) and st.get("game_over"):
        return
    try:
        docket_tick(session)
    except Exception:
        _log.debug("docket tick failed", exc_info=True)
    st = getattr(session, "cap_plot", None)
    if not isinstance(st, dict) or st.get("game_over"):
        return
    cur = int(getattr(session, "calendar_cursor", 0) or 0)
    a = st.get("active")
    if a and cur >= int(a["resolve"]):
        r = _rng("verdict", getattr(session, "session_id", ""), a["player_id"], a["resolve"])
        if r.random() < float(a["suspicion"]):
            plan = a.get("plan") or {}
            why = {"equipment": "The equipment manager confessed at the bar.", "fixer": "The fixer flipped for a plea deal.",
                   "solo": "Your fingerprints were all over it."}.get(plan.get("accomplice"), "The evidence pointed to you.")
            if plan.get("tracks") == "none":
                why = "Your phone records did most of the work."
            _arrest(session, why)
            return
        st["active"] = None
        _story(session, f"Police close the inquiry into {a['name']}", "Investigators found nothing they could prove. The case is closed. For now.", heat=60)
    due = st.get("blackmail_due")
    if due and cur >= int(due) and not st.get("blackmail_open"):
        st["blackmail_open"] = True
        pend = getattr(session, "pending_decisions", None)
        if not isinstance(pend, list):
            session.pending_decisions = pend = []
        who = st.get("blackmailer") or "someone"
        pend.append({"id": f"cap_plot_blackmail_{cur}", "kind": "cap_plot_blackmail", "requires_action": True, "title": "An envelope on your desk",
                     "description": f"A note from {who}: 'I remember everything. Pay up or the police get the whole story.'",
                     "options": [{"id": "pay", "label": "Pay quietly", "effect_summary": "Probably the end of it. Probably."},
                                 {"id": "refuse", "label": "Call the bluff", "effect_summary": "Maybe they won't talk."},
                                 {"id": "silence", "label": "Arrange a 'retirement' for them too", "effect_summary": "Two accidents in one year is a pattern."}]})
        session._sim_hard_stop = {"reason": "cap_plot"}


def resolve_plot_decision(session: Any, d: Dict[str, Any], cid: str) -> Dict[str, Any]:
    if str(d.get("kind") or "") == "cap_plot_arrest":
        return resolve_arrest_decision(session, d, cid)
    st = _state(session)
    st["blackmail_due"] = None
    st["blackmail_open"] = False
    r = _rng("blackmail", getattr(session, "session_id", ""), d.get("id"), cid)
    caught = {"pay": 0.05, "refuse": 0.35, "silence": 0.55}.get(cid, 0.2)
    if r.random() < caught:
        st["active"] = {"player_id": "", "name": "the blackmail case", "suspicion": 1.0, "start": 0, "resolve": 0,
                        "detective": r.choice(DETECTIVES), "kind": "blackmail", "plan": {}}
        _arrest(session, {"pay": "The payment was traced.", "refuse": "They went to the police.", "silence": "The second 'accident' gave you away."}[cid])
        return {"arrested": True}
    _story(session, "Quiet week in the front office", "Nothing to see here.", heat=40)
    return {"arrested": False}


# ---------------------------------------------------------------------------
# THE DOCKET: arrests that matter.
#
# Players get arrested (about seven a season league-wide, weighted to low character and
# volatility). Each case has a charge, an evidence read and a trial date; the verdict is
# hidden until then. Pre-trial leave and post-verdict suspensions really sit him (the
# conduct-games flags the lineup and ticker use). When it's your player you decide: stand by
# him, suspend him, or void his contract with no cap hit. Guess wrong and you pay for it.
#
# State: ``session.cap_plot["docket"]`` (cases) and ``["disgraced"]`` (permanent).

# 7 a year, with the user's club twice as likely, put someone in handcuffs nearly every
# season. The whole league now sees one or two, and your club is no likelier than any other.
ARRESTS_PER_SEASON = 1.5
USER_TEAM_WEIGHT = 1.0
SEASON_DAYS = 200.0

# id: (label, severity, what happened)
CHARGES: Dict[str, tuple] = {
    "dui": ("Impaired driving", "minor", "pulled over at 2 a.m. after a team dinner"),
    "reckless": ("Reckless driving", "minor", "clocked at 190 km/h on the highway in a borrowed supercar"),
    "disorderly": ("Disorderly conduct", "minor", "removed from a nightclub by police after a shouting match"),
    "bar_fight": ("Assault", "major", "charged after a bar fight left a man in hospital"),
    "betting": ("Betting on NHL games", "major", "accused of placing bets on league games through a friend's account"),
    "tax": ("Tax fraud", "major", "accused of hiding endorsement income through a shell company"),
    "possession": ("Possession with intent", "major", "arrested after police searched his car"),
    "hit_run": ("Hit-and-run", "severe", "accused of leaving the scene of a crash that injured a cyclist"),
    "felony_assault": ("Aggravated assault", "severe", "charged after a violent altercation outside his home"),
    "gambling_ring": ("Running an illegal gambling ring", "severe", "accused of running a high-stakes betting operation out of a condo"),
}
SEV: Dict[str, Dict[str, Any]] = {
    # leave: pre-trial league leave (games); susp: suspension on conviction; trial: days to verdict
    "minor": {"leave": 0, "susp": (3, 8), "trial": (14, 30), "fine": (0.5, 1.5), "cap": (0.0, 0.0), "pick": None, "rep": 0.03, "morale": 0.03},
    "major": {"leave": 3, "susp": (15, 30), "trial": (20, 40), "fine": (1.0, 2.5), "cap": (0.5, 1.5), "pick": 2, "rep": 0.06, "morale": 0.06},
    "severe": {"leave": 99, "susp": (82, 82), "trial": (25, 50), "fine": (2.0, 4.0), "cap": (1.5, 3.0), "pick": 1, "rep": 0.10, "morale": 0.10},
}
EVIDENCE_GUILT = {"weak": 0.30, "moderate": 0.60, "strong": 0.88}
EVIDENCE_TEXT = {"weak": "Thin. Police have one witness and a blurry video.",
                 "moderate": "Real. Police have witnesses and a timeline.",
                 "strong": "Damning. Police have video, texts and a paper trail."}

# Standing by a man who's convicted: one of these lands on you, on top of any league sanction.
PUNISHMENTS = [
    ("sponsors", "Sponsor exodus", "Your jersey-patch sponsor, the arena naming partner and a beer brand all walk the same morning. Revenue takes the hit."),
    ("fans", "Season-ticket revolt", "A fan group mails back 4,000 season tickets with your name on the envelope. Attendance and approval drop."),
    ("presser", "The apology presser", "The league orders you to read a two-page apology at a mandated presser, in a plain grey hoodie, while the owner watches from the side."),
    ("owner", "The owner's leash", "Ownership strips your final say on signings for the rest of the year. Your standing upstairs craters."),
]


def _sid(session: Any) -> str:
    return str(getattr(session, "session_id", "") or "")


def _lc(label: str) -> str:
    """'Betting on NHL games' -> 'betting on NHL games' (keeps acronyms)."""
    return label[:1].lower() + label[1:] if label else label


def _cur(session: Any) -> int:
    return int(getattr(session, "calendar_cursor", 0) or 0)


def _league(session: Any) -> Any:
    return getattr(getattr(session, "sim", None), "league", None)


def _teams(session: Any) -> List[Any]:
    return list((getattr(session, "team_by_id", None) or {}).values())


def _tid(team: Any) -> str:
    return str(getattr(team, "team_id", "") or getattr(team, "id", "") or "")


def _find_anywhere(session: Any, pid: str):
    ce = _ce()
    for t in _teams(session):
        for attr in ("roster", "ahl_roster", "injured_reserve", "echl_roster"):
            for p in list(getattr(t, attr, None) or []):
                if str(ce._player_id(p)) == str(pid):
                    return p, t
    for p in list(getattr(_league(session), "free_agents", None) or []):
        if str(ce._player_id(p)) == str(pid):
            return p, None
    return None, None


def _docket(session: Any) -> List[Dict[str, Any]]:
    st = _state(session)
    st.setdefault("docket", [])
    return st["docket"]


def _open_case(session: Any, pid: str) -> Optional[Dict[str, Any]]:
    for c in _docket(session):
        if c.get("player_id") == str(pid) and c.get("status") == "pending":
            return c
    return None


def is_disgraced(session: Any) -> bool:
    st = getattr(session, "cap_plot", None)
    return bool(isinstance(st, dict) and st.get("disgraced"))


def _ovr(p: Any) -> int:
    try:
        return int(round(float(_ce()._player_ovr(p))))
    except Exception:
        return 0


def _entity(session: Any, pid: str) -> Dict[str, Any]:
    return (getattr(session, "universe_players", None) or {}).get(str(pid)) or {}


def _player_morale(session: Any, pid: str, delta: float) -> None:
    try:
        from app.sim_engine.franchise.storyline_engine import _u_apply_profile_delta

        ent = _entity(session, pid)
        if ent:
            _u_apply_profile_delta(ent, "state.morale", delta)
            _u_apply_profile_delta(ent, "state.media_stress", abs(delta) * 0.8)
    except Exception:
        _log.debug("player morale failed", exc_info=True)


def _team_morale(team: Any, delta: float) -> None:
    st = getattr(team, "state", None)
    if st is None:
        return
    try:
        st.team_morale = max(0.0, min(1.0, float(getattr(st, "team_morale", 0.5)) + delta))
    except Exception:
        pass


def _org(session: Any, team_id: str, **deltas: float) -> None:
    try:
        from app.sim_engine.franchise.conduct_incidents import _team_org_bucket

        row = _team_org_bucket(session, team_id)
        for k, v in deltas.items():
            lo, hi = (0.55, 1.08) if k == "revenue_modifier" else (0.0, 1.0)
            row[k] = round(max(lo, min(hi, float(row.get(k, 0.6) or 0.6) + v)), 3)
    except Exception:
        _log.debug("org pressure failed", exc_info=True)


def _rep(team: Any, delta: float) -> None:
    rep = getattr(team, "reputation", None)
    if rep is None:
        return
    for attr in ("management_reputation", "league_reputation", "player_reputation"):
        try:
            setattr(rep, attr, max(0.0, min(1.0, float(getattr(rep, attr, 0.5)) + delta)))
        except Exception:
            pass


def _sit(session: Any, p: Any, games: int, status: str, reason: str, long_term: bool = False) -> None:
    """Really sit him: the conduct-games flags the lineup, roster and ticker read."""
    pid = str(_ce()._player_id(p))
    games = max(0, int(games))
    try:
        from app.sim_engine.franchise.storyline_engine import _u_set_player_availability

        _u_set_player_availability(session, pid, status=status, reason=reason, games=games)
    except Exception:
        _log.debug("availability failed", exc_info=True)
    try:
        cur = int(getattr(p, "_world_conduct_games_remaining", 0) or 0)
        p._world_conduct_games_remaining = max(cur, games)
        p._world_conduct_status = "league_suspended" if status != "investigative_leave" else "administrative_leave"
        p._unavailable_reason = reason
        # Gone for the year: the club gets his cap hit and his roster spot back until he
        # is cleared (roster_compliance.is_active_nhl_roster_player reads this).
        if long_term or status == "banned":
            p._unavailable_long = True
        _sync_cap_for(session, p)
    except Exception:
        pass


def _sync_cap_for(session: Any, p: Any) -> None:
    for t in _teams(session):
        if any(x is p for x in list(getattr(t, "roster", None) or [])):
            try:
                _ce().sync_team_cap_fields(t, _league(session))
            except Exception:
                _log.debug("cap sync failed", exc_info=True)
            return


def watch_availability(session: Any) -> None:
    """Tell the GM, once and plainly, when one of his players can't play and when he can again.

    Suspensions and leaves come from several systems. Whichever one benched him, this
    is the one place that makes sure the user hears about it.
    """
    from app.sim_engine.franchise.storyline_conduct import get_conduct_games_remaining, is_under_conduct_suspension

    ce = _ce()
    team = _user_team(session)
    if team is None:
        return
    seen = dict(getattr(session, "_availability_seen", None) or {})
    now: Dict[str, Any] = {}
    big_club = {id(p) for p in getattr(team, "roster", None) or []}  # user_season_alerts tells these, with the line-up change
    for p in list(getattr(team, "roster", None) or []) + list(getattr(team, "ahl_roster", None) or []):
        pid = str(ce._player_id(p))
        if not is_under_conduct_suspension(p):
            if pid in seen:
                p._unavailable_long = False
                _sync_cap_for(session, p)
                if id(p) in big_club:
                    continue
                _popup(session, f"avail_back:{pid}:{_cur(session)}", f"{ce._player_name(p)} can play again",
                       f"His {seen[pid]} is over. Put him back in your lines when you're ready.", interrupt=False,
                       player_id=pid, player_name=str(ce._player_name(p)))
            continue
        kind = "suspension" if str(getattr(p, "_world_conduct_status", "") or "") in ("", "league_suspended") else "leave"
        now[pid] = kind
        if pid in seen or id(p) in big_club or _open_case(session, pid):
            continue
        row = (getattr(session, "universe_player_availability", None) or {}).get(pid) or {}
        why = str(getattr(p, "_unavailable_reason", "") or row.get("reason") or "").strip()
        games = int(get_conduct_games_remaining(p) or 0)
        name = str(ce._player_name(p))
        out = f"He misses {games} {'game' if games == 1 else 'games'}." if games else "There is no return date yet."
        cap = " His cap hit comes off your books until he's back." if getattr(p, "_unavailable_long", False) else " His cap hit still counts."
        _popup(session, f"avail_out:{pid}:{_cur(session)}", f"{name} is {'suspended' if kind == 'suspension' else 'on leave'}",
               f"{('Reason: ' + why + '. ') if why else ''}{out}{cap}", interrupt=True, player_id=pid, player_name=name)
    session._availability_seen = now


def _unsit(session: Any, p: Any) -> None:
    pid = str(_ce()._player_id(p))
    try:
        p._world_conduct_games_remaining = 0
        p._world_conduct_status = ""
        p._unavailable_long = False
        p._unavailable_reason = ""
        _sync_cap_for(session, p)
    except Exception:
        pass
    store = dict(getattr(session, "universe_player_availability", None) or {})
    if pid in store:
        store[pid] = {**store[pid], "active": False, "games_remaining": 0, "days_remaining": 0, "status": "available"}
        session.universe_player_availability = store


def _void_contract(session: Any, p: Any, team: Any, why: str) -> float:
    """Morals-clause termination: off the roster, into free agency, no cap charge. Returns the hit freed."""
    ce = _ce()
    pid = str(ce._player_id(p))
    hit = _cap_hit(p)
    try:
        yrs = int(ce.buyout_remaining_years(p, team, _league(session)) or 0)
    except Exception:
        yrs = _years_left(p)
    try:
        from app.sim_engine.trades.trade_executor import _purge_player_id_from_team_lists

        _purge_player_id_from_team_lists(team, pid)
    except Exception:
        for attr in ("roster", "ahl_roster", "injured_reserve", "echl_roster"):
            setattr(team, attr, [x for x in list(getattr(team, attr, None) or []) if x is not p])
    league = _league(session)
    if league is not None:
        pool = list(getattr(league, "free_agents", None) or [])
        if p not in pool:
            pool.append(p)
            league.free_agents = pool
    try:
        p.contract = None
        p.cap_hit_m = 0
        p.aav_m = 0
        p.in_minors = False
        p.is_buried = False
        p._voided_by_team_id = _tid(team)
        p._voided_years = yrs
        p._voided_hit_m = round(hit, 3)
        p._voided_why = why
    except Exception:
        pass
    try:
        ce.sync_team_cap_fields(team, league)
    except Exception:
        _log.debug("cap sync failed", exc_info=True)
    return hit


def _grievance_dead_cap(session: Any, team: Any, p: Any, hit: float, years: int, source: str = "grievance") -> float:
    """Wrongful termination: his money comes back onto your cap, every season he had left."""
    ce = _ce()
    years = max(1, int(years or 1))
    sy = int(getattr(session, "season_calendar_year", 0) or 0)
    try:
        start = int(ce.buyout_start_year(_league(session), sy))
    except Exception:
        start = sy
    rows = list(getattr(team, "buyout_cap_hits", None) or [])
    for i in range(years):
        rows.append({"season": ce._season_label(start + i), "amount_m": round(hit, 3), "player_id": str(ce._player_id(p)),
                     "player_name": str(ce._player_name(p)), "source": source})
    team.buyout_cap_hits = rows
    try:
        ce.sync_team_cap_fields(team, _league(session))
    except Exception:
        pass
    return round(hit * years, 2)


def _record(p: Any, entry: Dict[str, Any]) -> None:
    try:
        rec = list(getattr(p, "criminal_record", None) or [])
        rec.append(entry)
        p.criminal_record = rec[-6:]
    except Exception:
        pass


def _popup(session: Any, key: str, headline: str, summary: str, interrupt: bool = True, **extra: Any) -> None:
    try:
        from services.franchise_sim import _append_showcase_popup, invalidate_session_payload_caches

        _append_showcase_popup(session, key, {"kind": "breaking_news", "headline": headline, "summary": summary,
                                              "source_label": "Legal desk", "interrupt_sim": interrupt, **extra})
        invalidate_session_payload_caches(session, "docket")
    except Exception:
        _log.debug("docket popup failed", exc_info=True)


def _team_story(session: Any, team: Any, headline: str, summary: str, heat: int = 80) -> None:
    try:
        from app.sim_engine.franchise.state import _record_storyline

        _record_storyline(session, {"headline": headline, "summary": summary, "team_id": _tid(team) if team is not None else "",
                                    "category": "major_news", "type": "legal", "priority": "HIGH", "heat": heat})
    except Exception:
        _log.debug("story failed", exc_info=True)


def _pick_suspect(session: Any, r: random.Random):
    ce = _ce()
    uid = str(getattr(session, "user_team_id", "") or "")
    try:
        from app.sim_engine.franchise.storyline_engine import _u_conduct_risk
    except Exception:
        _u_conduct_risk = None
    pool, w = [], []
    for t in _teams(session):
        for p in list(getattr(t, "roster", None) or []):
            if getattr(p, "retired", False) or getattr(p, "deceased", False):
                continue
            pid = str(ce._player_id(p))
            if _open_case(session, pid):
                continue
            risk = 0.05
            if _u_conduct_risk is not None:
                try:
                    risk = float(_u_conduct_risk(_entity(session, pid), p))
                except Exception:
                    pass
            if getattr(p, "criminal_record", None):
                risk *= 1.8  # repeat offenders
            if _tid(t) == uid:
                risk *= USER_TEAM_WEIGHT
            pool.append((p, t))
            w.append(max(0.01, risk))
    if not pool:
        return None, None
    return r.choices(pool, weights=w, k=1)[0]


def open_case(session: Any, p: Any, team: Any, *, charge: str = "", evidence: str = "", framed: bool = False,
              r: Optional[random.Random] = None) -> Dict[str, Any]:
    ce = _ce()
    cur = _cur(session)
    pid = str(ce._player_id(p))
    r = r or _rng("arrest", _sid(session), pid, cur)
    if not charge:
        charge = r.choices(list(CHARGES), weights=[1.8, 1.3, 1.3, 1.0, 0.6, 0.6, 0.4, 0.15, 0.15, 0.1], k=1)[0]
    label, sev, what = CHARGES[charge]
    if not evidence:
        evidence = r.choices(["weak", "moderate", "strong"], weights=[0.3, 0.4, 0.3], k=1)[0]
    guilty = True if framed else (r.random() < EVIDENCE_GUILT[evidence])
    lo, hi = SEV[sev]["trial"]
    cal_len = len(getattr(session, "nhl_calendar", None) or []) or (cur + hi + 1)
    trial = max(cur + 1, min(cur + r.randint(lo, hi), cal_len - 1))
    case = {"id": f"case_{pid}_{cur}", "player_id": pid, "name": str(ce._player_name(p)), "team_id": _tid(team) if team is not None else "",
            "team_name": str(getattr(team, "name", "") or ""), "charge": charge, "charge_label": label, "severity": sev, "what": what,
            "evidence": evidence, "guilty": bool(guilty), "framed": bool(framed), "opened": cur, "trial": trial,
            "status": "pending", "choice": "", "voided": False, "cap_hit_m": round(_cap_hit(p), 2), "years_left": _years_left(p),
            "season": int(getattr(session, "season_calendar_year", 0) or 0)}
    _docket(session).append(case)
    st = _state(session)
    st["docket"] = st["docket"][-60:]
    leave = SEV[sev]["leave"]
    if leave:
        days = max(1, case["trial"] - cur)
        _sit(session, p, min(leave * 30, max(2, int(round(days / 2.2)))) if leave >= 99 else leave, "investigative_leave", f"Arrested: {label}", long_term=leave >= 99)
    _player_morale(session, pid, -12 if sev != "minor" else -6)
    if team is not None:
        _team_morale(team, -SEV[sev]["morale"] * 0.5)
        _org(session, _tid(team), media_heat=0.15 if sev != "minor" else 0.06, fan_approval=-0.03, sponsor_confidence=-0.03)
    return case


def _ai_choice(case: Dict[str, Any], p: Any) -> str:
    hit = float(case.get("cap_hit_m") or 0)
    if case["evidence"] == "strong" and (hit >= 3.0 or case["severity"] == "severe"):
        return "void"
    if case["severity"] != "minor" and case["evidence"] != "weak":
        return "suspend"
    return "stand"


def _arrest_decision(session: Any, case: Dict[str, Any], p: Any) -> None:
    pend = getattr(session, "pending_decisions", None)
    if not isinstance(pend, list):
        session.pending_decisions = pend = []
    did = f"cap_plot_arrest_{case['id']}"
    if any(isinstance(d, dict) and d.get("id") == did for d in pend):
        return
    hit, yrs = float(case.get("cap_hit_m") or 0), int(case.get("years_left") or 0)
    sev = case["severity"]
    days = max(0, case["trial"] - _cur(session))
    leave = "The league has put him on leave until the verdict, and his cap hit is off your books until then." if SEV[sev]["leave"] >= 99 else "The league has put him on leave." if SEV[sev]["leave"] else "The league is letting him play until the verdict."
    money = f"${hit:.2f}M a year, {yrs} more {'year' if yrs == 1 else 'years'}" if hit > 0 else "no NHL contract"
    desc = (f"{case['name']} ({_ovr(p)} OVR) was {case['what']}. Charge: {case['charge_label']}. "
            f"Evidence: {EVIDENCE_TEXT[case['evidence']]} Verdict in about {days} days. {leave} Contract: {money}. "
            "Nobody knows how this ends. You have to choose now.")
    void_risk = f"If he's acquitted, a grievance puts ${hit:.2f}M a year back on your cap as dead money." if hit > 0 else "If he's acquitted, he'll hate you."
    pend.append({"id": did, "kind": "cap_plot_arrest", "requires_action": True, "title": f"{case['name']} arrested",
                 "description": desc, "player_id": case["player_id"], "player_name": case["name"], "case_id": case["id"],
                 "meta": {"player_id": case["player_id"], "player_name": case["name"], "case_id": case["id"]},
                 "options": [
                     {"id": "stand", "label": "Stand by him", "effect_summary": "The room loves loyalty. If he's convicted, the league and your sponsors punish you."},
                     {"id": "suspend", "label": "Suspend him until the verdict", "effect_summary": "He sits every game until the trial. If he's acquitted, he may never forgive you."},
                     {"id": "void", "label": "Void his contract", "effect_summary": f"Morals clause: he's gone today, no cap hit. {void_risk}"},
                 ]})
    session._sim_hard_stop = {"reason": "cap_plot"}


def _apply_choice(session: Any, case: Dict[str, Any], cid: str) -> Dict[str, Any]:
    p, team = _find_anywhere(session, case["player_id"])
    case["choice"] = cid
    out: Dict[str, Any] = {"choice": cid}
    if p is None or team is None:
        return out
    if cid == "suspend":
        days = max(1, case["trial"] - _cur(session))
        _sit(session, p, max(2, int(round(days / 2.2))), "suspended", f"Team suspension: {case['charge_label']}")
        _player_morale(session, case["player_id"], -8)
        _org(session, _tid(team), fan_approval=0.02, sponsor_confidence=0.03)
        out["effect_summary"] = f"{case['name']} is suspended until the verdict."
    elif cid == "void":
        freed = _void_contract(session, p, team, f"Morals clause: {case['charge_label']}")
        case["voided"] = True
        case["voided_by"] = _tid(team)
        case["void_years"] = int(getattr(p, "_voided_years", 0) or 0)
        _player_morale(session, case["player_id"], -20)
        _org(session, _tid(team), fan_approval=0.04, sponsor_confidence=0.05)
        out.update({"cap_freed_m": round(freed, 2), "effect_summary": f"{case['name']}'s contract is void. ${freed:.2f}M off your cap."})
    else:
        _team_morale(team, 0.03)
        _org(session, _tid(team), locker_room_trust=0.05, media_heat=0.05, sponsor_confidence=-0.03)
        out["effect_summary"] = f"You stand by {case['name']}. The room noticed."
    return out


def resolve_arrest_decision(session: Any, d: Dict[str, Any], cid: str) -> Dict[str, Any]:
    cid = cid if cid in ("stand", "suspend", "void") else "stand"
    case_id = str(d.get("case_id") or (d.get("meta") or {}).get("case_id") or "")
    case = next((c for c in _docket(session) if c.get("id") == case_id), None)
    if case is None:
        return {"effect_summary": "The case has already closed."}
    res = _apply_choice(session, case, cid)
    try:
        from services.franchise_sim import invalidate_session_payload_caches

        invalidate_session_payload_caches(session, "docket")
    except Exception:
        pass
    return res


def _punish_loyalty(session: Any, case: Dict[str, Any], team: Any, r: random.Random) -> List[str]:
    """You stood by a man who was convicted."""
    sev = case["severity"]
    lines: List[str] = []
    spec = SEV[sev]
    if spec["pick"] or spec["cap"][1] > 0:
        try:
            from services.espionage import _sanction, _sanction_line

            san = _sanction(session, _tid(team), "conduct_cover", spec["fine"], spec["cap"], spec["pick"], r)
            if san:
                lines.append(f"League sanction for standing by him: {_sanction_line(san)}.")
        except Exception:
            _log.debug("sanction failed", exc_info=True)
    kind, title, blurb = r.choice(PUNISHMENTS)
    if kind == "sponsors":
        _org(session, _tid(team), sponsor_confidence=-0.25, revenue_modifier=-0.08)
    elif kind == "fans":
        _org(session, _tid(team), fan_approval=-0.18, revenue_modifier=-0.04)
    elif kind == "presser":
        _org(session, _tid(team), media_heat=0.25, owner_confidence=-0.08)
    else:
        _org(session, _tid(team), owner_confidence=-0.22)
    _rep(team, -spec["rep"])
    lines.append(f"{title}: {blurb}")
    return lines


def _verdict(session: Any, case: Dict[str, Any]) -> None:
    r = _rng("verdict", _sid(session), case["id"])
    p, team = _find_anywhere(session, case["player_id"])
    uid = str(getattr(session, "user_team_id", "") or "")
    owner_id = case.get("voided_by") or case.get("team_id") or ""
    owner = (getattr(session, "team_by_id", None) or {}).get(owner_id)
    mine = owner_id == uid
    name = case["name"]
    sev = case["severity"]
    lines: List[str] = []
    if case["guilty"]:
        case["status"] = "convicted"
        lo, hi = SEV[sev]["susp"]
        games = r.randint(lo, hi)
        if p is not None:
            _sit(session, p, games, "banned" if sev == "severe" else "suspended", f"Convicted: {case['charge_label']}")
            _record(p, {"charge": case["charge_label"], "season": case["season"], "verdict": "convicted", "framed": case["framed"]})
            _player_morale(session, case["player_id"], -15)
        headline = f"{name} found guilty of {_lc(case['charge_label'])}"
        summary = f"{name} was convicted. The league suspended him {'for a full season' if sev == 'severe' else f'{games} games'}."
        if sev == "severe" and not case["voided"] and p is not None and team is not None:
            freed = _void_contract(session, p, team, f"Terminated after conviction: {case['charge_label']}")
            case["voided"] = True
            lines.append(f"The league terminated his contract. ${freed:.2f}M comes off the {case['team_name'] or 'team'} cap.")
        if owner is not None:
            _team_morale(owner, -SEV[sev]["morale"])
            if case["choice"] == "stand":
                lines += _punish_loyalty(session, case, owner, r)
            elif case["choice"] == "void":
                _rep(owner, 0.03)
                _org(session, owner_id, fan_approval=0.05, sponsor_confidence=0.06)
                lines.append("Voiding him early looks smart now. Sponsors and fans back the front office.")
            elif case["choice"] == "suspend":
                _rep(owner, 0.01)
                lines.append("Suspending him was the right call. The league noted it.")
    else:
        case["status"] = "acquitted"
        if p is not None:
            _unsit(session, p)
            _player_morale(session, case["player_id"], 10)
        headline = f"{name} acquitted of {_lc(case['charge_label'])}"
        summary = f"A jury found {name} not guilty. He's free to play."
        if owner is not None:
            if case["voided"] and case.get("voided_by") == owner_id and p is not None:
                yrs = int(case.get("void_years") or getattr(p, "_voided_years", 0) or 0)
                hit = float(getattr(p, "_voided_hit_m", 0) or case.get("cap_hit_m") or 0)
                total = _grievance_dead_cap(session, owner, p, hit, yrs) if hit > 0 and yrs > 0 else 0.0
                _rep(owner, -0.06)
                _org(session, owner_id, media_heat=0.2, locker_room_trust=-0.15, owner_confidence=-0.06)
                _team_morale(owner, -0.06)
                if total:
                    lines.append(f"Wrongful termination: an arbitrator puts ${hit:.2f}M a year back on your cap as dead money ({yrs} {'season' if yrs == 1 else 'seasons'}, ${total:.2f}M in all).")
                lines.append(f"{name} rents a billboard across from your arena: 'NOT GUILTY. STILL UNEMPLOYED.' The locker room trusts you less.")
            elif case["choice"] == "stand":
                _team_morale(owner, 0.06)
                _rep(owner, 0.03)
                _org(session, owner_id, locker_room_trust=0.10)
                lines.append("You stood by him and he was cleared. The room would run through a wall for you.")
            elif case["choice"] == "suspend" and p is not None and team is not None:
                _player_morale(session, case["player_id"], -12)
                lines.append(f"{name} hasn't forgotten you benched him for something he didn't do.")
                if r.random() < 0.45:
                    try:
                        from services.trade_demand_engine import open_trade_demand

                        open_trade_demand(session, p, team, reason="management", calendar_idx=_cur(session), force_formal=True)
                        lines.append(f"{name} has asked for a trade.")
                    except Exception:
                        _log.debug("trade demand failed", exc_info=True)
    case["verdict_lines"] = lines
    _team_story(session, owner, headline, " ".join([summary, *lines]), heat=88 if mine else 70)
    if mine:
        _popup(session, f"verdict:{case['id']}", headline, " ".join([summary, *lines]), interrupt=True, player_id=case["player_id"], player_name=name)


def _enforce_disgrace(session: Any) -> None:
    st = _state(session)
    if not st.get("disgraced"):
        return
    team = _user_team(session)
    rep = getattr(team, "reputation", None) if team is not None else None
    if rep is not None:
        for attr, cap in (("management_reputation", 0.08), ("league_reputation", 0.10), ("player_reputation", 0.18)):
            try:
                if float(getattr(rep, attr, 0.5)) > cap:
                    setattr(rep, attr, cap)
            except Exception:
                pass
    esp = getattr(session, "espionage", None)
    if isinstance(esp, dict) and float(esp.get("infamy") or 0) < 1.0:
        esp["infamy"] = 1.0
    elif esp is None:
        session.espionage = {"infamy": 1.0}


def _disgrace(session: Any, why: str, r: random.Random) -> List[str]:
    st = _state(session)
    team = _user_team(session)
    st["disgraced"] = {"season": int(getattr(session, "season_calendar_year", 0) or 0), "why": why}
    lines = [why, "Your GM reputation is ruined. Permanently. Agents won't return calls, players won't sign, and every GM in the league now charges you a premium."]
    if team is not None:
        try:
            from services.espionage import _sanction, _sanction_line

            san = _sanction(session, _tid(team), "false_report", (3.0, 5.0), (2.0, 3.5), 1, r)
            if san:
                lines.append(f"League sanction: {_sanction_line(san)}.")
        except Exception:
            _log.debug("sanction failed", exc_info=True)
        _org(session, _tid(team), owner_confidence=-0.30, fan_approval=-0.20, sponsor_confidence=-0.25, media_heat=0.4, revenue_modifier=-0.06)
        _team_morale(team, -0.12)
    _enforce_disgrace(session)
    _story(session, "GM exposed for framing his own player", " ".join(lines), heat=100)
    return lines


def docket_tick(session: Any) -> None:
    cur = _cur(session)
    st = _state(session)
    if int(st.get("docket_day", -1)) == cur:
        return
    st["docket_day"] = cur
    _enforce_disgrace(session)
    # Verdicts and frame exposures.
    season = int(getattr(session, "season_calendar_year", 0) or 0)
    for case in list(_docket(session)):
        # The calendar cursor restarts each season: a case left over from last year is due now.
        if case.get("status") == "pending" and (cur >= int(case.get("trial") or 0) or int(case.get("season") or season) < season):
            _verdict(session, case)
    watch = st.get("frame_watch")
    if isinstance(watch, dict) and (cur >= int(watch.get("resolve") or 0) or int(watch.get("season") or season) < season):
        st["frame_watch"] = None
        r = _rng("frame_watch", _sid(session), watch.get("player_id"), watch.get("resolve"))
        if r.random() < float(watch.get("exposure") or 0):
            lines = _disgrace(session, f"{watch.get('leak', 'Someone')} talked. The case against {watch.get('name')} was a setup and it leads straight to you.", r)
            p, _t = _find_anywhere(session, str(watch.get("player_id") or ""))
            team = _user_team(session)
            if p is not None:
                _unsit(session, p)
                if team is not None and float(watch.get("hit") or 0) > 0:
                    total = _grievance_dead_cap(session, team, p, float(watch["hit"]), int(watch.get("years") or 1), source="frame_restitution")
                    lines.append(f"Restitution: his full contract is back on your cap as dead money (${total:.2f}M).")
            case = next((c for c in _docket(session) if c.get("id") == watch.get("case_id")), None)
            if case:
                case["status"] = "exonerated"
            _popup(session, f"frame_exposed:{watch.get('player_id')}", "THE FRAME-UP IS EXPOSED", " ".join(lines), interrupt=True, game_over=False)
            session._sim_hard_stop = {"reason": "cap_plot"}
    # New arrests.
    try:
        watch_availability(session)
    except Exception:
        _log.debug("availability watch failed", exc_info=True)
    r = _rng("docket_day", _sid(session), cur)
    if r.random() >= ARRESTS_PER_SEASON / SEASON_DAYS:
        return
    p, team = _pick_suspect(session, r)
    if p is None:
        return
    case = open_case(session, p, team, r=r)
    uid = str(getattr(session, "user_team_id", "") or "")
    if case["team_id"] == uid:
        _team_story(session, team, f"{case['name']} arrested", f"{case['name']} was {case['what']}. Charge: {case['charge_label']}.", heat=90)
        _arrest_decision(session, case, p)
    else:
        choice = _ai_choice(case, p)
        _apply_choice(session, case, choice)
        verb = {"void": "voided his contract", "suspend": "suspended him until the verdict", "stand": "are standing by him"}[choice]
        _team_story(session, team, f"{case['name']} arrested", f"{case['name']} was {case['what']}. Charge: {case['charge_label']}. "
                    f"The {case['team_name']} {verb}.", heat=72)
        if case["severity"] != "minor":
            _popup(session, f"arrest:{case['id']}", f"{case['name']} arrested", f"The {case['team_name']} player was {case['what']}. "
                   f"Charge: {case['charge_label']}. His team {verb}.", interrupt=False)


def docket_payload(session: Any) -> Dict[str, Any]:
    cases = []
    for c in reversed(_docket(session)[-20:]):
        cases.append({k: c.get(k) for k in ("id", "player_id", "name", "team_id", "team_name", "charge_label", "severity", "evidence",
                                             "status", "choice", "voided", "verdict_lines")} | {"days_to_verdict": max(0, int(c.get("trial") or 0) - _cur(session))})
    return {"cases": cases, "disgraced": (getattr(session, "cap_plot", None) or {}).get("disgraced")}


# ---------------------------------------------------------------------------
# THE FRAME JOB: pin a crime on him and let the morals clause void the deal.

FRAME_STAGES: Dict[str, List[tuple]] = {
    "charge": [
        ("betting", "He's been betting on our games", "Nothing voids a deal faster. The league digs hard into these.", 0.0, 0.08),
        ("tax", "Tax fraud through a shell company", "Paperwork crimes are easy to fake. And easy to audit.", 0.06, 0.04),
        ("possession", "Possession with intent", "Police love a car search. Forensics love your fingerprints.", -0.04, 0.06),
        ("disorderly", "Nightclub disorderly conduct", "Small charge, small heat. Might not be enough to void the deal.", 0.10, -0.06),
    ],
    "evidence": [
        ("plant", "Plant it in his stall", "You have the keys to the room. So do 40 other people.", 0.08, 0.05),
        ("footage", "Doctored security footage", "The video guy says it's 'basically undetectable'.", 0.04, -0.02),
        ("witness", "Pay a 'witness'", "A bartender who'll swear to anything for $20,000.", 0.02, 0.10),
        ("slips", "Forge betting slips and texts", "A burner phone that 'belongs' to him.", 0.05, 0.02),
    ],
    "tip": [
        ("police", "Anonymous tip to police", "Cops follow up. Cops also trace tips.", 0.05, 0.02),
        ("insider", "Leak it to a hockey insider", "Twitter convicts him in an hour. Reporters protect sources. Mostly.", 0.02, -0.04),
        ("league", "Tip the league's integrity hotline", "The league acts fast and asks who called.", 0.08, 0.06),
    ],
    "accomplice": [
        ("solo", "Do it yourself", "No loose ends. No expertise either.", -0.10, -0.06),
        ("fixer", "The fixer", "A professional. Expensive. Remembers everything.", 0.12, 0.05),
        ("agent", "His own agent (for a cut)", "He's already shopping a new client.", 0.06, 0.10),
    ],
    "tracks": [
        ("burner", "Burner phones and cash", "Careful people get caught less.", 0.0, -0.08),
        ("lawyer", "Run it through your lawyer", "Privilege covers a lot. Not everything.", 0.0, -0.04),
        ("none", "Don't bother", "Who would ever suspect the GM?", 0.0, 0.14),
    ],
}
FRAME_TITLE = {"charge": "The charge", "evidence": "The evidence", "tip": "The tip-off", "accomplice": "Accomplice", "tracks": "Cover your tracks"}
FRAME_COMBOS = [
    {"when": {"charge": "betting", "evidence": "slips"}, "success": 0.06},
    {"when": {"charge": "tax", "evidence": "plant"}, "success": -0.10},
    {"when": {"accomplice": "fixer", "tracks": "burner"}, "suspicion": -0.04},
    {"when": {"accomplice": "agent", "tracks": "none"}, "suspicion": 0.10},
    {"when": {"evidence": "witness", "tip": "police"}, "suspicion": 0.06},
]


def frame_options(session: Any, player_id: str) -> Dict[str, Any]:
    if is_game_over(session):
        return {"ok": False, "game_over": game_over_payload(session)}
    p, _team = _find(session, player_id)
    if p is None:
        return {"ok": False, "reason": "He has to be on your roster."}
    st = _state(session)
    blocked = ""
    if _open_case(session, str(player_id)):
        blocked = "He's already got a case open. Let it play out."
    elif _cap_hit(p) < 0.9:
        blocked = "His cap hit is too small to be worth the risk."
    elif _years_left(p) < 1:
        blocked = "His deal is about to expire anyway."
    elif st.get("frame_watch"):
        blocked = "Your last setup is still being looked at. Lie low."
    elif int(getattr(session, "season_calendar_year", 0) or 0) - int(st.get("frame_season") or -99) < 2:
        blocked = "Two of your players caught in scandals this close together would look like a pattern."
    return {
        "ok": True, "mode": "frame", "player_id": str(player_id), "player_name": str(_ce()._player_name(p)), "cap_hit_m": round(_cap_hit(p), 2),
        "years_left": _years_left(p), "motive": round(_motive(session, p), 3), "blocked": blocked,
        "base_success": 0.52, "base_suspicion": 0.22, "min_suspicion": 0.12, "combos": FRAME_COMBOS,
        "stages": [{"id": k, "title": FRAME_TITLE[k], "options": [{"id": o[0], "label": o[1], "blurb": o[2], "success": o[3], "suspicion": o[4]} for o in v]}
                   for k, v in FRAME_STAGES.items()],
        "disgraced": st.get("disgraced"),
        "investigation": None,
    }


def _frame_score(session: Any, p: Any, plan: Dict[str, str]) -> Dict[str, float]:
    succ, susp = 0.52, 0.22 + _motive(session, p)
    for stage, opts in FRAME_STAGES.items():
        o = next((x for x in opts if x[0] == plan.get(stage)), None)
        if o is None:
            raise ValueError(f"Pick an option for {FRAME_TITLE[stage]}")
        succ += o[3]
        susp += o[4]
    for c in FRAME_COMBOS:
        if all(plan.get(k) == v for k, v in c["when"].items()):
            succ += float(c.get("success") or 0)
            susp += float(c.get("suspicion") or 0)
    # Good character makes it a harder sell: nobody believes it of a choir boy.
    try:
        from app.sim_engine.franchise.storyline_engine import _player_character_0_100

        char = float(_player_character_0_100(p))
        succ -= max(0.0, char - 70) * 0.006
    except Exception:
        pass
    return {"success": max(0.12, min(0.88, succ)), "suspicion": max(0.12, min(0.95, susp))}


def frame_execute(session: Any, player_id: str, plan: Dict[str, str], confirm: bool = False) -> Dict[str, Any]:
    opts = frame_options(session, player_id)
    if not opts.get("ok"):
        return opts
    if opts.get("blocked"):
        return {"ok": False, "reason": opts["blocked"]}
    if not confirm:
        return {"ok": False, "reason": "Confirm you really want to go through with this."}
    p, team = _find(session, player_id)
    sc = _frame_score(session, p, plan)
    st = _state(session)
    cur = _cur(session)
    r = _rng("frame", _sid(session), player_id, cur)
    name = str(_ce()._player_name(p))
    hit = round(_cap_hit(p), 2)
    try:
        years = int(_ce().buyout_remaining_years(p, team, _league(session)) or 0) or _years_left(p)
    except Exception:
        years = _years_left(p)
    st["frame_season"] = int(getattr(session, "season_calendar_year", 0) or 0)
    recap = []
    for stage in opts["stages"]:
        pick = next((o for o in stage["options"] if o["id"] == plan.get(stage["id"])), None)
        if pick:
            recap.append({"stage": stage["title"], "choice": pick["label"], "blurb": pick["blurb"]})
    odds = {"success_pct": int(round(sc["success"] * 100)), "caught_pct": int(round(sc["suspicion"] * 100))}
    charge = plan.get("charge") or "disorderly"
    label = CHARGES.get(charge, CHARGES["disorderly"])[0]
    base = {"ok": True, "mode": "frame", "player_name": name, "team_name": str(getattr(team, "name", "") or ""), "plan_recap": recap,
            "odds": odds, "cap_hit_m": hit, "years_left": years, "charge_label": label}
    st.setdefault("history", []).append({"player_id": str(player_id), "name": name, "plan": dict(plan), "kind": "frame", "cursor": cur,
                                         "success_chance": round(sc["success"], 3), "suspicion": round(sc["suspicion"], 3)})
    if r.random() > sc["success"]:
        # It falls apart on day one, and everyone can see whose fingerprints are on it.
        lines = _disgrace(session, f"Investigators took one look at the case against {name} and called it what it was: a setup by his own GM.", r)
        _player_morale(session, str(player_id), -25)
        try:
            from services.trade_demand_engine import open_trade_demand

            open_trade_demand(session, p, team, reason="management", calendar_idx=cur, force_formal=True)
            lines.append(f"{name} has demanded a trade. He'll never play for you willingly again.")
        except Exception:
            _log.debug("trade demand failed", exc_info=True)
        st["history"][-1]["outcome"] = "exposed"
        session._sim_hard_stop = {"reason": "cap_plot"}
        return {**base, "outcome": "exposed", "fallout": lines, "disgraced": st.get("disgraced"),
                "message": "It fell apart. Everyone knows it was you."}
    # It sticks: charges filed, league voids the deal under the morals clause.
    case = open_case(session, p, team, charge=charge, evidence="strong", framed=True, r=r)
    freed = _void_contract(session, p, team, f"Morals clause: {label}")
    case["voided"] = True
    case["voided_by"] = _tid(team)
    case["choice"] = "void"
    case["void_years"] = years
    leak = {"fixer": "The fixer", "agent": "His agent", "solo": "A forensic accountant"}.get(plan.get("accomplice"), "Someone")
    st["frame_watch"] = {"player_id": str(player_id), "name": name, "case_id": case["id"], "exposure": sc["suspicion"], "hit": hit,
                         "years": years, "resolve": cur + r.randint(20, 60), "leak": leak, "season": int(getattr(session, "season_calendar_year", 0) or 0)}
    st["history"][-1]["outcome"] = "stuck"
    _team_story(session, team, f"{name} charged: {_lc(label)}", f"{name} has been charged. The club has voided his contract under the morals clause.", heat=92)
    return {**base, "outcome": "stuck", "cap_freed_m": round(freed, 2), "cap_freed_total_m": round(freed * max(1, years), 2),
            "exposure_pct": odds["caught_pct"], "message": f"It stuck. {name} is charged and his contract is void.",
            "fallout": [f"{name} has been charged with {_lc(label)}. His contract is void under the morals clause.",
                        f"${freed:.2f}M a year is off your cap, with no dead money.",
                        f"{leak} knows. Over the next few weeks there's a {odds['caught_pct']}% chance the truth comes out.",
                        "If it does: your GM reputation is ruined forever, and his whole contract lands back on your cap."]}
