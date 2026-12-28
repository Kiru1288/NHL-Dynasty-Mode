"""Back-channel leverage: spies, honey traps and blackmail between GMs.

You (the user GM)
  Hire someone to dig up dirt on a rival GM. When it comes back you choose how hard to
  lean on him: a quiet word (his players come cheaper for a while) or a full squeeze
  (much cheaper, much riskier). If you're caught, the whole league hears about it:
  infamy goes up, every GM charges you more, and the GM you targeted turns it around on
  you (his players cost you more and he gets yours cheap).

AI GMs against you
  Rarely a rival starts grooming you. Small "anonymous" deposits show up in your
  scouting budget under vague memos. Nothing pops up. If you notice and audit your books
  you can catch it early. If you don't, the rival eventually calls: the money came from
  him, he has receipts, and he wants one of your players for junk.

AI cap plots
  Very rarely an AI club makes a bad contract "disappear" the way you can. A police
  inquiry follows. If they're caught the league hits them with a fine, a cap penalty and
  a forfeited first-round pick, and the GM is fired.

Every trade effect goes through ``trade_multipliers`` (read by trade_value.evaluate_package_value
via the trade context). State: ``session.espionage``.
"""

from __future__ import annotations

import hashlib
import random
from typing import Any, Dict, List, Optional, Tuple
import logging as _logging_swallow

_log = _logging_swallow.getLogger(__name__)

# id -> label, blurb, cost ($), base success, base catch
ASSETS: Dict[str, Tuple[str, str, int, float, float]] = {
    "insider": ("Disgruntled insider", "His old executive assistant still has the group chats. Cheap, a bit unreliable.", 175_000, 0.46, 0.08),
    "investigator": ("Private investigator", "An ex-cop with a long lens follows him for a month.", 260_000, 0.55, 0.11),
    "lover": ("A 'chance' romance", "Someone charming bumps into him at the hotel bar on a road trip. Photos follow.", 450_000, 0.70, 0.20),
    "hacker": ("Burner-phone hacker", "Gets into his texts in a week. Leaves fingerprints.", 340_000, 0.64, 0.27),
}

# id -> label, blurb, discount on his players, extra catch risk, days it lasts, trades it covers
APPROACHES: Dict[str, Tuple[str, str, float, float, int, int]] = {
    "nudge": ("A quiet word", "Let him know you know. He gives you friendly prices for a while.", 0.15, 0.04, 75, 2),
    "squeeze": ("The full squeeze", "Spell it out. He'll sell you anyone cheap, and he'll hate you forever.", 0.30, 0.16, 50, 2),
}

SCHEME_MEMOS = [
    "Booster club contribution", "Equipment vendor rebate", "Anonymous alumni gift", "Charter travel credit",
    "Sponsor activation bonus", "Arena naming-rights true-up", "Foundation matching grant", "Scouting combine refund",
]
FALLBACK_GMS = ["Doug Pelletier", "Ray Hendricks", "Brent Sauvé", "Marty Kowalski", "Glen Ashworth", "Pierre Lachance",
                "Kirk Halvorsen", "Dale Moreau", "Barry Lindqvist", "Ken Truro", "Wes Okonkwo", "Luc Gendron"]
AI_PLOT_CAUSES = ["a freak Zamboni malfunction", "a very sketchy charter flight", "a team bowling night 'mishap'",
                  "an unlicensed snowmobile tour", "a mascot-related incident nobody will explain"]
DETECTIVES = ["Det. Sgt. Margot Lavoie", "Inspector Ray Kowalchuk", "Det. Dana Whitlock", "Det. Lt. Marcus Okafor"]

AUDIT_COST = 60_000
AUDIT_COOLDOWN = 14
INFAMY_TRADE_MARKUP = 0.25  # at infamy 1.0 every GM charges you 25% more
AI_PLOT_DAILY_P = 0.0008  # ~1 in 7 seasons league-wide
SCHEME_DAILY_P = 0.0009  # ~24% a season with nothing to hide; real secrets (see blackmail_odds) raise it


# ---------------------------------------------------------------------------
# helpers

def _rng(*parts: Any) -> random.Random:
    return random.Random(int(hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()[:12], 16))


def _state(session: Any) -> Dict[str, Any]:
    st = getattr(session, "espionage", None)
    if not isinstance(st, dict):
        st = {}
        try:
            session.espionage = st
        except Exception:
            pass
    st.setdefault("rev", 0)
    st.setdefault("infamy", 0.0)
    st.setdefault("history", [])
    st.setdefault("active_op", None)
    st.setdefault("leverage", {})
    st.setdefault("grudges", {})
    st.setdefault("squeezed_by", {})
    st.setdefault("scheme", None)
    st.setdefault("ai_plots", [])
    st.setdefault("news", [])
    return st


def _bump(st: Dict[str, Any]) -> None:
    st["rev"] = int(st.get("rev") or 0) + 1


def _cur(session: Any) -> int:
    return int(getattr(session, "calendar_cursor", 0) or 0)


def _sid(session: Any) -> str:
    return str(getattr(session, "session_id", "") or "")


def _uid(session: Any) -> str:
    return str(getattr(session, "user_team_id", "") or "")


def _tid(team: Any) -> str:
    return str(getattr(team, "team_id", None) or getattr(team, "id", "") or "")


def _teams(session: Any) -> List[Any]:
    tb = getattr(session, "team_by_id", None) or {}
    if tb:
        return list(tb.values())
    league = getattr(getattr(session, "sim", None), "league", None)
    return list(getattr(league, "teams", None) or [])


def _team(session: Any, tid: str) -> Any:
    return (getattr(session, "team_by_id", None) or {}).get(str(tid))


def _team_name(team: Any) -> str:
    return str(getattr(team, "name", None) or getattr(team, "abbreviation", None) or "A club")


def _abbr(team: Any) -> str:
    return str(getattr(team, "abbreviation", None) or getattr(team, "abbr", None) or _tid(team))[:4].upper()


def gm_name(session: Any, team: Any) -> str:
    n = str(getattr(team, "gm_name", "") or "").strip()
    if n:
        return n
    r = _rng("gm", _sid(session), _tid(team), int(getattr(team, "_gm_generation", 0) or 0))
    return FALLBACK_GMS[r.randrange(len(FALLBACK_GMS))]


def _paranoia(session: Any, team: Any) -> float:
    """How careful this GM is (0..0.08 extra catch chance). Stable per GM."""
    return round(_rng("paranoia", _sid(session), _tid(team), gm_name(session, team)).random() * 0.08, 3)


def _pid(p: Any) -> str:
    return str(getattr(p, "id", None) or getattr(p, "player_id", "") or "")


def _pname(p: Any) -> str:
    return str(getattr(p, "name", None) or getattr(getattr(p, "identity", None), "name", None) or "A player")


def _ovr(p: Any) -> float:
    try:
        from services import contract_economy as ce

        return float(ce._player_ovr(p))
    except Exception:
        return float(getattr(p, "overall", 0) or getattr(p, "ovr", 0) or 0)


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
        from services import contract_economy as ce

        return int(ce._contract_years_remaining(p) or 0)
    except Exception:
        return 0


def _scouting(session: Any) -> Dict[str, Any]:
    from services.franchise_scouting import _ensure_scouting_state

    return _ensure_scouting_state(session)


def _budget_left(session: Any) -> float:
    s = _scouting(session)
    return max(0.0, float(s.get("budget") or 0) - float(s.get("used_budget") or 0))


def _charge(session: Any, amount: float, memo: str) -> None:
    s = _scouting(session)
    s["used_budget"] = float(s.get("used_budget") or 0) + float(amount)
    led = s.setdefault("budget_ledger", [])
    led.append({"day": _cur(session), "label": memo, "amount": -int(round(amount))})
    s["budget_ledger"] = led[-40:]


def _story(session: Any, headline: str, summary: str, team_id: str = "", heat: int = 70) -> None:
    try:
        from app.sim_engine.franchise.state import _record_storyline

        _record_storyline(session, {"headline": headline, "summary": summary, "team_id": team_id or _uid(session),
                                    "category": "major_news", "type": "investigation", "priority": "HIGH", "heat": heat})
    except Exception:
        _log.debug("story failed", exc_info=True)
    st = _state(session)
    st["news"] = (st.get("news") or [])[-11:] + [{"day": _cur(session), "headline": headline, "summary": summary}]


def _popup(session: Any, key: str, headline: str, summary: str, interrupt: bool = False) -> None:
    try:
        from services.franchise_sim import _append_showcase_popup

        _append_showcase_popup(session, key, {"kind": "breaking_news", "headline": headline, "summary": summary,
                                              "source_label": "Around the league", "interrupt_sim": interrupt})
    except Exception:
        _log.debug("popup failed", exc_info=True)


def _decision(session: Any, did: str, kind: str, title: str, description: str, options: List[Dict[str, str]], **extra: Any) -> None:
    pend = getattr(session, "pending_decisions", None)
    if not isinstance(pend, list):
        session.pending_decisions = pend = []
    if any(isinstance(d, dict) and d.get("id") == did for d in pend):
        return
    pend.append({"id": did, "kind": kind, "requires_action": True, "title": title, "description": description,
                 "options": options, **extra})
    session._sim_hard_stop = {"reason": "daily_tick_decision"}


def _invalidate(session: Any) -> None:
    try:
        session._trade_eval_cache = None
    except Exception:
        pass
    try:
        from services.franchise_sim import invalidate_session_payload_caches

        invalidate_session_payload_caches(session, "espionage")
    except Exception:
        pass


def _set_mgmt_rep(team: Any, delta: float) -> None:
    rep = getattr(team, "reputation", None)
    if rep is None:
        return
    for attr in ("management_reputation", "league_reputation"):
        try:
            setattr(rep, attr, max(0.0, min(1.0, float(getattr(rep, attr, 0.5)) + delta)))
        except Exception:
            pass


def _add_infamy(session: Any, amount: float) -> None:
    st = _state(session)
    st["infamy"] = round(max(0.0, min(1.0, float(st.get("infamy") or 0) + amount)), 3)
    ut = _team(session, _uid(session))
    if ut is not None:
        _set_mgmt_rep(ut, -amount * 0.6)


def _sanction(session: Any, team_id: str, kind: str, fine: Tuple[float, float], cap: Tuple[float, float],
              pick_round: Optional[int], rng: random.Random, season: Optional[int] = None) -> Dict[str, Any]:
    """League sanction via the storyline sanction ledger (fine, season cap penalty, forfeited pick).

    ``season`` overrides the season it is charged to: in July the cap that matters is next season's.
    """
    try:
        from app.sim_engine.franchise import storyline_engine as se

        season = int(season if season is not None else se._u_current_meta(session)[2])
        sid = f"sanction_esp_{hashlib.sha1(f'{team_id}|{_cur(session)}|{kind}'.encode()).hexdigest()[:10]}"
        san: Dict[str, Any] = {"id": sid, "source_event_id": sid, "team_id": str(team_id), "event_type": kind, "season": season,
                               "active": True, "fine_m": round(rng.uniform(*fine), 2), "cap_penalty_m": round(rng.uniform(*cap), 2),
                               "forfeited_picks": []}
        if pick_round:
            san["forfeited_picks"].append({"team_id": str(team_id), "draft_year": season + 1, "round": int(pick_round), "source_event_id": sid})
        rows = list(getattr(session, "universe_team_sanctions", None) or [])
        rows.append(san)
        session.universe_team_sanctions = rows[-80:]
        se._u_enforce_sanction(session, san)
        try:
            from services.contract_economy import sync_team_cap_fields

            sync_team_cap_fields(_team(session, team_id), getattr(getattr(session, "sim", None), "league", None))
        except Exception:
            pass
        return san
    except Exception:
        _log.debug("sanction failed", exc_info=True)
        return {}


def _sanction_line(san: Dict[str, Any]) -> str:
    bits = []
    if san.get("fine_m"):
        bits.append(f"a ${float(san['fine_m']):.1f}M fine")
    if san.get("cap_penalty_m"):
        bits.append(f"a ${float(san['cap_penalty_m']):.1f}M cap penalty this season")
    picks = [p for p in (san.get("forfeited_picks") or []) if p.get("status") == "forfeited"]
    if picks:
        r = int(picks[0].get("round") or 1)
        bits.append(f"a forfeited {'first' if r == 1 else 'second'}-round pick")
    return ", ".join(bits[:-1]) + (" and " if len(bits) > 1 else "") + (bits[-1] if bits else "a fine")


# ---------------------------------------------------------------------------
# trade effects (read by trade_value.evaluate_package_value)

def trade_multipliers(session: Any) -> Dict[str, Any]:
    """{"out": {tid: mult on what that AI club gives you}, "in": {tid: mult on what it receives from you}}."""
    st = getattr(session, "espionage", None)
    if not isinstance(st, dict):
        return {}
    cur = _cur(session)
    uid = _uid(session)
    infamy = float(st.get("infamy") or 0)
    base = 1.0 + INFAMY_TRADE_MARKUP * infamy
    out: Dict[str, float] = {}
    inn: Dict[str, float] = {}
    for t in _teams(session):
        tid = _tid(t)
        if not tid or tid == uid:
            continue
        m = base
        lv = (st.get("leverage") or {}).get(tid)
        if lv and int(lv.get("until") or 0) >= cur and int(lv.get("uses_left") or 0) > 0:
            m *= float(lv.get("mult") or 1.0)
        g = (st.get("grudges") or {}).get(tid)
        if g and int(g.get("until") or 0) >= cur:
            m *= float(g.get("mult") or 1.0)
        if abs(m - 1.0) > 1e-6:
            out[tid] = round(m, 4)
        sq = (st.get("squeezed_by") or {}).get(tid)
        if sq and int(sq.get("until") or 0) >= cur:
            inn[tid] = round(float(sq.get("in_mult") or 1.0), 4)
    if not out and not inn:
        return {}
    return {"out": out, "in": inn, "rev": int(st.get("rev") or 0)}


def on_user_trade(session: Any, assets_by_team: Dict[str, Any]) -> None:
    """A completed trade with a club you have leverage on uses one charge (and may leak)."""
    st = getattr(session, "espionage", None)
    if not isinstance(st, dict):
        return
    uid = _uid(session)
    for tid in [str(t) for t in (assets_by_team or {}).keys() if str(t) != uid]:
        lv = (st.get("leverage") or {}).get(tid)
        if not lv or int(lv.get("uses_left") or 0) <= 0:
            continue
        lv["uses_left"] = int(lv["uses_left"]) - 1
        r = _rng("leverage_use", _sid(session), tid, _cur(session), lv["uses_left"])
        if r.random() < float(lv.get("leak_p") or 0.05):
            lv["uses_left"] = 0
            _caught(session, tid, lv.get("asset") or "investigator", why="a lopsided deal made other GMs ask questions")
        _bump(st)
    _invalidate(session)


# ---------------------------------------------------------------------------
# the user's operations

def room_payload(session: Any) -> Dict[str, Any]:
    st = _state(session)
    cur = _cur(session)
    uid = _uid(session)
    targets = []
    for t in sorted(_teams(session), key=_team_name):
        tid = _tid(t)
        if not tid or tid == uid:
            continue
        lv = (st.get("leverage") or {}).get(tid)
        g = (st.get("grudges") or {}).get(tid)
        targets.append({
            "team_id": tid, "team_name": _team_name(t), "abbr": _abbr(t), "gm": gm_name(session, t),
            "paranoia_pct": int(round(_paranoia(session, t) / 0.08 * 100)),
            "leverage": ({"discount_pct": int(round((1 - float(lv["mult"])) * 100)), "days_left": max(0, int(lv["until"]) - cur),
                          "uses_left": int(lv.get("uses_left") or 0)} if lv and int(lv.get("until") or 0) >= cur and int(lv.get("uses_left") or 0) > 0 else None),
            "grudge": ({"markup_pct": int(round((float(g["mult"]) - 1) * 100)), "days_left": max(0, int(g["until"]) - cur)}
                       if g and int(g.get("until") or 0) >= cur else None),
            "times_targeted": sum(1 for h in st.get("history") or [] if h.get("team_id") == tid),
        })
    op = st.get("active_op")
    infamy = float(st.get("infamy") or 0)
    return {
        "infamy_pct": int(round(infamy * 100)),
        "infamy_label": "Clean" if infamy < 0.08 else "Whispers" if infamy < 0.25 else "Notorious" if infamy < 0.55 else "Pariah",
        "league_markup_pct": int(round(INFAMY_TRADE_MARKUP * infamy * 100)),
        "budget_left": int(round(_budget_left(session))),
        "assets": [{"id": k, "label": v[0], "blurb": v[1], "cost": v[2], "success_pct": int(round(v[3] * 100)), "catch_pct": int(round(v[4] * 100))}
                   for k, v in ASSETS.items()],
        "approaches": [{"id": k, "label": v[0], "blurb": v[1], "discount_pct": int(v[2] * 100), "extra_catch_pct": int(v[3] * 100),
                        "days": v[4], "trades": v[5]} for k, v in APPROACHES.items()],
        "targets": targets,
        "active_op": ({"team_name": op["team_name"], "gm": op["gm"], "asset": ASSETS[op["asset"]][0],
                       "days_left": max(0, int(op["resolve"]) - cur), "progress_pct": int(max(0, min(100, (cur - int(op["start"])) / max(1, int(op["resolve"]) - int(op["start"])) * 100)))}
                      if op else None),
        "audit": {"cost": AUDIT_COST, "ready_in": max(0, int(st.get("last_audit", -999)) + AUDIT_COOLDOWN - cur)},
        "history": list(reversed((st.get("history") or [])[-8:])),
        "blackmail_odds": blackmail_odds(session),
        "news": list(reversed((st.get("news") or [])[-6:])),
        "squeezed_by": [{"team_name": _team_name(_team(session, k)), "days_left": max(0, int(v["until"]) - cur)}
                        for k, v in (st.get("squeezed_by") or {}).items() if int(v.get("until") or 0) >= cur and _team(session, k) is not None],
    }


def _odds(session: Any, team: Any, asset: str) -> Tuple[float, float]:
    st = _state(session)
    _lab, _b, _cost, succ, catch = ASSETS[asset]
    repeat = sum(1 for h in st.get("history") or [] if h.get("team_id") == _tid(team))
    catch += _paranoia(session, team) + 0.15 * float(st.get("infamy") or 0) + 0.08 * repeat
    succ -= _paranoia(session, team) * 0.8
    return max(0.15, min(0.92, succ)), max(0.03, min(0.75, catch))


def hire(session: Any, team_id: str, asset: str) -> Dict[str, Any]:
    st = _state(session)
    if st.get("active_op"):
        raise ValueError("You already have someone in the field. Wait for the report.")
    if asset not in ASSETS:
        raise ValueError("Unknown asset.")
    team = _team(session, team_id)
    if team is None or str(team_id) == _uid(session):
        raise ValueError("Pick another club's GM.")
    cost = ASSETS[asset][2]
    if _budget_left(session) < cost:
        raise ValueError(f"This costs ${cost:,.0f} off the books and only ${_budget_left(session):,.0f} of discretionary (scouting) money is left.")
    succ, catch = _odds(session, team, asset)
    cur = _cur(session)
    r = _rng("op", _sid(session), team_id, asset, cur)
    _charge(session, cost, "Consulting retainer")
    st["active_op"] = {"id": f"op_{cur}_{team_id}", "team_id": str(team_id), "team_name": _team_name(team), "gm": gm_name(session, team),
                       "asset": asset, "cost": cost, "start": cur, "resolve": cur + r.randint(6, 14), "success": succ, "catch": catch}
    _bump(st)
    _invalidate(session)
    return room_payload(session)


def _caught(session: Any, team_id: str, asset: str, why: str) -> None:
    st = _state(session)
    cur = _cur(session)
    team = _team(session, team_id)
    gm = gm_name(session, team) if team is not None else "a rival GM"
    _add_infamy(session, 0.28)
    st.setdefault("grudges", {})[str(team_id)] = {"mult": 1.35, "until": cur + 365}
    st.setdefault("squeezed_by", {})[str(team_id)] = {"in_mult": 0.80, "until": cur + 180}
    st.setdefault("leverage", {}).pop(str(team_id), None)
    me = _team_name(_team(session, _uid(session)))
    _story(session, f"{me} GM caught spying on {gm}",
           f"The league is looking into reports that the {me} front office hired {ASSETS.get(asset, ASSETS['investigator'])[0].lower()} to dig up dirt on {gm}: {why}. "
           f"Other GMs are already raising their prices on any call from your office.", heat=90)
    _decision(session, f"espionage_caught_{cur}_{team_id}", "espionage_caught", "The league is on the phone",
              f"It's out: everyone knows you went after {gm}. He now has dirt on you too, and his players will cost you more for a year. How do you handle the commissioner?",
              [{"id": "deny", "label": "Deny everything", "effect_summary": "No admission. If they prove it, the fine is bigger."},
               {"id": "apologize", "label": "Public apology", "effect_summary": "Fine now, and the league forgives a little faster."},
               {"id": "scapegoat", "label": "Blame a rogue scout", "effect_summary": "Fire someone. Scouting reputation takes the hit."}],
              team_id=str(team_id))
    _bump(st)


def _resolve_op(session: Any) -> None:
    st = _state(session)
    op = st.get("active_op")
    if not op or _cur(session) < int(op["resolve"]):
        return
    st["active_op"] = None
    r = _rng("verdict", _sid(session), op["id"])
    hit = r.random() < float(op["success"])
    caught = r.random() < float(op["catch"]) * (1.0 if hit else 0.6)
    rec = {"day": _cur(session), "team_id": op["team_id"], "team_name": op["team_name"], "gm": op["gm"], "asset": ASSETS[op["asset"]][0],
           "outcome": "caught" if caught else "dirt" if hit else "nothing"}
    st["history"] = (st.get("history") or [])[-30:] + [rec]
    if caught:
        _caught(session, op["team_id"], op["asset"], why="your contact got sloppy")
        return
    if not hit:
        _decision(session, f"espionage_dry_{op['id']}", "espionage_dry", "The envelope came back thin",
                  f"Your {ASSETS[op['asset']][0].lower()} spent ${op['cost']:,.0f} following {op['gm']} and came back with nothing you can use. At least nobody noticed.",
                  [{"id": "ok", "label": "Write it off", "effect_summary": "The money is gone."}], team_id=op["team_id"])
        return
    dirt = {"lover": "photos from a road trip he really doesn't want his wife to see",
            "investigator": "proof he's been tipping off an agent about his own free-agent targets",
            "insider": "group chats where he trashes his owner and his own captain",
            "hacker": "texts arranging an under-the-table bonus for a player"}[op["asset"]]
    _decision(session, f"espionage_dirt_{op['id']}", "espionage_dirt", f"You have something on {op['gm']}",
              f"Your contact delivered: {dirt}. Nobody knows you have it. How hard do you lean on the {op['team_name']} GM?",
              [{"id": "nudge", "label": APPROACHES["nudge"][0], "effect_summary": f"His players {int(APPROACHES['nudge'][2]*100)}% cheaper for {APPROACHES['nudge'][4]} days or {APPROACHES['nudge'][5]} trades. Low risk."},
               {"id": "squeeze", "label": APPROACHES["squeeze"][0], "effect_summary": f"{int(APPROACHES['squeeze'][2]*100)}% cheaper for {APPROACHES['squeeze'][4]} days or {APPROACHES['squeeze'][5]} trades. He may go to the league."},
               {"id": "burn", "label": "Burn it", "effect_summary": "Shred the file. No risk, no reward."}],
              team_id=op["team_id"], asset=op["asset"], catch=op["catch"])


# ---------------------------------------------------------------------------
# AI scheme against you (gradual)

def covert_budget_bonus(session: Any) -> float:
    """Deposits still sitting in this season's scouting budget (survives the revenue reset)."""
    st = getattr(session, "espionage", None)
    sc = (st or {}).get("scheme") if isinstance(st, dict) else None
    if not sc or sc.get("stage") not in ("grooming", "hooked"):
        return 0.0
    return float(sc.get("total") or 0)


def _secret_trade_demand(session: Any) -> Optional[Tuple[Any, Dict[str, Any]]]:
    """An open trade request on your roster that hasn't leaked: the player's agent knows, nobody else."""
    try:
        from services.trade_demand_engine import ensure_trade_demands
    except Exception:
        return None
    ut = _team(session, _uid(session))
    if ut is None:
        return None
    roster = {_pid(p): p for p in list(getattr(ut, "roster", None) or []) if not getattr(p, "retired", False)}
    best = None
    for pid, row in (ensure_trade_demands(session) or {}).items():
        if not isinstance(row, dict) or str(row.get("status") or "") != "open" or row.get("leaked"):
            continue
        p = roster.get(str(pid))
        if p is not None and (best is None or _ovr(p) > _ovr(best[0])):
            best = (p, row)
    return best


def _recent_spy_job(session: Any) -> Optional[Dict[str, Any]]:
    """One of your own spy jobs that never got caught: the contractor still has the invoices."""
    st = _state(session)
    cur = _cur(session)
    jobs = [h for h in (st.get("history") or []) if h.get("outcome") in ("dirt", "nothing") and cur - int(h.get("day") or 0) <= 540
            and not h.get("turned")]
    return jobs[-1] if jobs else None


def blackmail_odds(session: Any) -> Dict[str, Any]:
    """Daily chance a rival starts working on you, and why. Reactive: real secrets raise it."""
    st = _state(session)
    reasons: List[str] = []
    p = SCHEME_DAILY_P
    if _secret_trade_demand(session):
        p *= 2.5
        reasons.append("a player's trade request hasn't gone public yet")
    if _recent_spy_job(session):
        p *= 2.0
        reasons.append("a contractor you hired still has the invoices")
    if st.get("grudges"):
        p *= 1.6
        reasons.append("a rival GM holds a grudge")
    p = min(p, 0.012)
    season = 1.0 - (1.0 - p) ** 300
    return {"daily": round(p, 5), "season": round(season, 3), "reasons": reasons}


def _start_scheme(session: Any, r: random.Random) -> None:
    st = _state(session)
    uid = _uid(session)
    cands = [t for t in _teams(session) if _tid(t) and _tid(t) != uid]
    if not cands:
        return
    grudges = [t for t in cands if _tid(t) in (st.get("grudges") or {})]
    team = r.choice(grudges) if grudges and r.random() < 0.7 else r.choice(cands)
    cur = _cur(session)
    # Pick the strongest real leverage first; a cash offer is the fallback, and it's opt-in.
    kinds: List[Tuple[str, float]] = [("booster", 1.0)]
    td = _secret_trade_demand(session)
    if td:
        kinds.append(("trade_demand", 3.0))
    job = _recent_spy_job(session)
    if job:
        kinds.append(("spy_contractor", 2.5))
    tot = sum(w for _, w in kinds)
    roll = r.random() * tot
    kind = kinds[-1][0]
    for k, w in kinds:
        roll -= w
        if roll <= 0:
            kind = k
            break
    sc = {"team_id": _tid(team), "team_name": _team_name(team), "gm": gm_name(session, team), "kind": kind,
          "start": cur, "deposits": [], "total": 0.0, "detected": False}
    if kind == "booster":
        amt = int(round((140_000 + r.randint(0, 120_000)) / 5_000) * 5_000)
        sc.update({"stage": "offered", "offer": amt, "hook_at": r.randint(3, 5)})
        _decision(session, f"espionage_offer_{cur}", "espionage_offer", "A booster wants to help",
                  f"A group calling itself the 'North Shore Hockey Fund' wants to pay into your scouting budget: ${amt:,.0f} now, "
                  f"more over the season. Cash goes through a numbered company. No paperwork, no name on it. Clubs aren't allowed "
                  f"to take secret money from outside the league's books, and nobody gives away money for free.",
                  [{"id": "take", "label": "Take the money", "effect_summary": f"+${amt:,.0f} scouting budget now and more later. Someone will want something back."},
                   {"id": "trace", "label": "Take it, then trace it", "effect_summary": f"Pay ${AUDIT_COST:,.0f} for forensic accountants to follow the money first."},
                   {"id": "decline", "label": "Turn it down", "effect_summary": "Nothing happens. Your owner likes the clean books."}],
                  team_id=sc["team_id"])
    elif kind == "trade_demand":
        p, row = td
        sc.update({"stage": "brewing", "call_at": cur + r.randint(1, 4), "player_id": _pid(p), "player_name": _pname(p),
                   "demand_day": str(row.get("opened_iso") or ""), "complaint": str(row.get("primary_complaint") or "")})
    else:
        job["turned"] = True
        paid = float(ASSETS.get(next((k for k, v in ASSETS.items() if v[0] == job.get("asset")), "investigator"), ASSETS["investigator"])[2])
        ask = int(round(paid * (1.0 + r.random() * 0.6) / 5_000) * 5_000)
        sc.update({"stage": "brewing", "call_at": cur + r.randint(2, 6), "job": dict(job), "ask": ask,
                   "team_id": str(job.get("team_id") or sc["team_id"]), "team_name": job.get("team_name") or sc["team_name"]})
    st["scheme"] = sc
    _bump(st)


def _scheme_deposit(session: Any, sc: Dict[str, Any]) -> None:
    cur = _cur(session)
    r = _rng("deposit", _sid(session), sc["team_id"], cur)
    n = len(sc["deposits"])
    amt = int(sc.pop("offer", 0) or 0) or int(round((28_000 + n * 9_000 + r.randint(0, 24_000)) / 5_000) * 5_000)
    memo = SCHEME_MEMOS[r.randrange(len(SCHEME_MEMOS))]
    sc["deposits"].append({"day": cur, "amount": amt, "memo": memo})
    sc["total"] = float(sc.get("total") or 0) + amt
    sc["next"] = cur + r.randint(6, 12)
    s = _scouting(session)
    s["budget"] = float(s.get("budget") or 0) + amt
    led = s.setdefault("budget_ledger", [])
    led.append({"day": cur, "label": memo, "amount": amt})
    s["budget_ledger"] = led[-40:]


def _hook_target(session: Any) -> Optional[Any]:
    ut = _team(session, _uid(session))
    roster = [p for p in list(getattr(ut, "roster", None) or []) if not getattr(p, "retired", False)]
    roster.sort(key=_ovr, reverse=True)
    pool = roster[3:10] or roster[:3]
    if not pool:
        return None
    return _rng("hook_target", _sid(session), _cur(session)).choice(pool)


def _junk_player(team: Any) -> Optional[Any]:
    pool = [p for p in list(getattr(team, "roster", None) or []) if not getattr(p, "retired", False)]
    pool.sort(key=_ovr)
    return pool[0] if pool else None


def _trades_frozen(session: Any) -> bool:
    try:
        from services.franchise_sim import publish_trade_deadline_state

        return bool(publish_trade_deadline_state(session).get("freeze_active"))
    except Exception:
        return False


def _spring_hook(session: Any, sc: Dict[str, Any]) -> None:
    sc["stage"] = "hooked"
    kind = sc.get("kind") or "booster"
    them = _team(session, sc["team_id"])
    frozen = _trades_frozen(session)
    did = f"espionage_hook_{sc['start']}"

    if kind == "trade_demand":
        p = None
        ut = _team(session, _uid(session))
        for x in list(getattr(ut, "roster", None) or []):
            if _pid(x) == sc.get("player_id"):
                p = x
        junk = _junk_player(them) if (them is not None and p is not None and not frozen) else None
        sc["hook"] = {"player_id": sc.get("player_id") if junk else "", "player_name": sc.get("player_name"),
                      "junk_id": _pid(junk) if junk else "", "junk_name": _pname(junk) if junk else "", "day": _cur(session)}
        when = f" on {sc['demand_day']}" if sc.get("demand_day") else ""
        why = f" ({sc['complaint'].rstrip('.')})" if sc.get("complaint") else ""
        ask = (f"Send him to us for {sc['hook']['junk_name']} and it never gets out." if junk
               else "The deadline's passed, so it's cash: $750,000 into our 'community fund' and it never gets out.")
        _decision(session, did, "espionage_hook", f"{sc['gm']} knows about {sc['player_name']}",
                  f"\"{sc['player_name']}'s agent talks too much. He asked you for a trade{when}{why}, and you've kept it in-house. "
                  f"The day that's public, every GM knows you have to move him, his price falls through the floor and your room picks sides. {ask}\"",
                  [{"id": "comply", "label": "Give him what he wants", "effect_summary": "It stays quiet. You lose the player for junk, or pay $750K."},
                   {"id": "refuse", "label": "Let him leak it", "effect_summary": "The demand goes public: his trade value drops hard and the room gets tense."},
                   {"id": "confess", "label": "Report the tampering", "effect_summary": "It goes public anyway, on your terms. The league may punish him."}],
                  team_id=sc["team_id"], scheme_kind=kind)
        return

    if kind == "spy_contractor":
        job = sc.get("job") or {}
        ask = int(sc.get("ask") or 300_000)
        _decision(session, did, "espionage_hook", "Your old contractor is calling",
                  f"\"Remember me? I did the {str(job.get('asset') or 'surveillance').lower()} job on {job.get('gm') or 'that GM'} for you. "
                  f"I kept the invoices, the texts and the bank transfers, all with your club's name on them. Things are tight for me right now. "
                  f"${ask:,.0f} and I lose the folder. Otherwise {job.get('gm') or 'he'} gets it, and so does the commissioner.\"",
                  [{"id": "comply", "label": "Pay him", "effect_summary": f"-${ask:,.0f} scouting budget. He might come back for more."},
                   {"id": "refuse", "label": "Call his bluff", "effect_summary": "About even odds he follows through, and you're caught spying."},
                   {"id": "confess", "label": "Go to the league first", "effect_summary": "You admit the spying: smaller fine, less infamy, and he's done."}],
                  team_id=str(job.get("team_id") or sc["team_id"]), scheme_kind=kind)
        return

    # booster: you knowingly took off-book money
    target = None if frozen else _hook_target(session)
    junk = _junk_player(them) if (them is not None and target is not None) else None
    sc["hook"] = {"player_id": _pid(target) if target else "", "player_name": _pname(target) if target else "",
                  "junk_id": _pid(junk) if junk else "", "junk_name": _pname(junk) if junk else "", "day": _cur(session)}
    total = int(sc["total"])
    ask = (f"Send us {sc['hook']['player_name']} for {sc['hook']['junk_name']}." if target and junk
           else f"Send back double: ${total * 2:,.0f}.")
    _decision(session, did, "espionage_hook", f"A call from {sc['gm']}",
              f"\"About that 'North Shore Hockey Fund'. ${total:,.0f} over {len(sc['deposits'])} deposits. That was us. "
              f"You said yes on a recorded line, and a club taking secret money from another club's owner is collusion. "
              f"The league voids deals and fires GMs for less. Here's what keeps it quiet: {ask}\"",
              [{"id": "comply", "label": "Do what he says", "effect_summary": "It stays quiet. He'll have you on a leash for a while."},
               {"id": "refuse", "label": "Call his bluff", "effect_summary": "He leaks it. Infamy, the money gets clawed back, maybe a fine."},
               {"id": "confess", "label": "Go to the league first", "effect_summary": "You lose the money and some face. He gets sanctioned."}],
              team_id=sc["team_id"], scheme_kind="booster")


def _leak_trade_demand(session: Any, player_id: str, *, on_your_terms: bool) -> str:
    """Make the demand public with real effects: crisis stage 3 trade value and lost trust."""
    try:
        from services import trade_demand_engine as tde
    except Exception:
        return ""
    row = (tde.ensure_trade_demands(session) or {}).get(str(player_id))
    if not isinstance(row, dict):
        return ""
    row["leaked"] = True
    row["public_demand"] = True
    stage = 2 if on_your_terms else 3
    row["crisis_stage"] = max(int(row.get("crisis_stage") or 1), stage)
    p = None
    ut = _team(session, _uid(session))
    for x in list(getattr(ut, "roster", None) or []):
        if _pid(x) == str(player_id):
            p = x
    if p is not None:
        try:
            _m, after = tde._apply_crisis_value_state(p, crisis_stage=stage, base_before=float(row.get("value_before") or 0.0))
            row["value_after"] = round(float(after), 1)
            pst = tde.ensure_player_storyline_state(p)
            pst["gm_trust"] = max(0.05, float(pst.get("gm_trust", 0.72)) - (0.04 if on_your_terms else 0.12))
        except Exception:
            _log.debug("leak effects failed", exc_info=True)
    return str(row.get("player_name") or "")


def audit(session: Any) -> Dict[str, Any]:
    st = _state(session)
    cur = _cur(session)
    if cur < int(st.get("last_audit", -999)) + AUDIT_COOLDOWN:
        raise ValueError("Your accountants just went through the books. Try again in a couple of weeks.")
    if _budget_left(session) < AUDIT_COST:
        raise ValueError(f"A forensic audit costs ${AUDIT_COST:,.0f} and the scouting budget can't cover it.")
    _charge(session, AUDIT_COST, "Forensic accounting")
    st["last_audit"] = cur
    sc = st.get("scheme")
    result: Dict[str, Any] = {"found": False, "message": "The books are clean. Every dollar in the budget is accounted for."}
    if sc and sc.get("stage") == "grooming" and sc.get("deposits"):
        p = min(0.95, 0.30 + 0.12 * len(sc["deposits"]))
        if _rng("audit", _sid(session), cur).random() < p:
            sc["detected"] = True
            sc["stage"] = "detected"
            total = int(sc["total"])
            result = {"found": True, "message": f"Found it: ${total:,.0f} in deposits traced back to a shell company owned by the {sc['team_name']}."}
            _decision(session, f"espionage_found_{sc['start']}", "espionage_found", f"The money came from the {sc['team_name']}",
                      f"Your accountants traced {len(sc['deposits'])} 'anonymous' deposits (${total:,.0f}) to a shell company run out of {sc['gm']}'s office. "
                      f"He was grooming you for blackmail. You caught it before he called.",
                      [{"id": "report", "label": "Report him to the league", "effect_summary": "He's sanctioned. You hand the money back."},
                       {"id": "flip", "label": "Turn it on him", "effect_summary": "Keep it quiet, keep the money, and now you have leverage on him."},
                       {"id": "return", "label": "Send it back quietly", "effect_summary": "The money goes back. Nobody ever talks about it."}],
                      team_id=sc["team_id"])
        else:
            result = {"found": False, "message": "Nothing jumped out, but a few line items were oddly vague. The accountants want another look later."}
    _bump(st)
    _invalidate(session)
    return {**result, "room": room_payload(session)}


# ---------------------------------------------------------------------------
# AI cap plots (very rare)

def _maybe_ai_plot(session: Any) -> None:
    st = _state(session)
    phase = str(getattr(session, "phase", "") or "").lower()
    if phase not in ("regular", "preseason"):
        return
    year = int(getattr(session, "season_calendar_year", 0) or 0)
    if int(st.get("ai_plot_season", -1)) == year:
        return
    cur = _cur(session)
    r = _rng("ai_plot", _sid(session), cur)
    if r.random() > AI_PLOT_DAILY_P:
        return
    uid = _uid(session)
    best = None
    for t in _teams(session):
        if _tid(t) == uid:
            continue
        for p in list(getattr(t, "roster", None) or []):
            if getattr(p, "retired", False) or getattr(p, "deceased", False):
                continue
            hit, yrs = _cap_hit(p), _years_left(p)
            if hit < 3.0 or yrs < 2:
                continue
            overpay = hit - max(0.8, (_ovr(p) - 62) * 0.38)
            score = overpay * yrs
            if overpay > 1.5 and (best is None or score > best[0]):
                best = (score, t, p)
    if best is None:
        return
    _score, team, p = best
    st["ai_plot_season"] = year
    cause = AI_PLOT_CAUSES[r.randrange(len(AI_PLOT_CAUSES))]
    name, tid, hit = _pname(p), _tid(team), _cap_hit(p)
    try:
        from services.player_mourning import on_player_death

        on_player_death(session, p, team, cause, suspicious=True, source="ai_plot")
    except Exception:
        _log.debug("mourning failed", exc_info=True)
    try:
        from app.sim_engine.trades.trade_executor import _purge_player_id_from_team_lists

        _purge_player_id_from_team_lists(team, _pid(p))
    except Exception:
        team.roster = [x for x in list(getattr(team, "roster", None) or []) if x is not p]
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
        pass
    st["ai_plots"] = (st.get("ai_plots") or [])[-10:] + [{
        "team_id": tid, "team_name": _team_name(team), "gm": gm_name(session, team), "player": name, "cap_m": round(hit, 2),
        "start": cur, "resolve": cur + r.randint(20, 45), "suspicion": round(0.35 + r.random() * 0.3, 3),
        "detective": DETECTIVES[r.randrange(len(DETECTIVES))], "resolved": False}]
    _popup(session, f"ai_plot:{tid}:{cur}", f"{name} dies in {cause}",
           f"The {_team_name(team)} confirmed {name} died in {cause}. He had {_years_left(p) or 'several'} years left at ${hit:.1f}M a season, "
           f"and some people around the league noticed how convenient that is. Police have opened an inquiry.", interrupt=True)
    _bump(st)


def _resolve_ai_plots(session: Any) -> None:
    st = _state(session)
    cur = _cur(session)
    for a in st.get("ai_plots") or []:
        if a.get("resolved") or cur < int(a["resolve"]):
            continue
        a["resolved"] = True
        r = _rng("ai_plot_verdict", _sid(session), a["team_id"], a["start"])
        if r.random() < float(a["suspicion"]):
            san = _sanction(session, a["team_id"], "CAP_PLOT", (4.0, 9.0), (4.0, 8.0), 1, r)
            team = _team(session, a["team_id"])
            if team is not None:
                try:
                    team._gm_generation = int(getattr(team, "_gm_generation", 0) or 0) + 1
                    if getattr(team, "gm_name", None):
                        team.gm_name = ""
                except Exception:
                    pass
                _set_mgmt_rep(team, -0.25)
            a["outcome"] = "caught"
            a["sanction"] = _sanction_line(san)
            msg = (f"{a['detective']} arrested {a['gm']} over the death of {a['player']}. The league stripped him of the job and hit the "
                   f"{a['team_name']} with {_sanction_line(san)}.")
            _story(session, f"{a['team_name']} GM arrested", msg, team_id=a["team_id"], heat=95)
            _popup(session, f"ai_plot_caught:{a['team_id']}:{cur}", f"{a['team_name']} GM arrested", msg, interrupt=False)
        else:
            a["outcome"] = "closed"
            _story(session, f"Inquiry into {a['player']}'s death closed",
                   f"Police found nothing they could prove against the {a['team_name']}. Around the league, nobody quite believes it.", team_id=a["team_id"], heat=55)
        _bump(st)


# ---------------------------------------------------------------------------
# daily tick + decisions

def daily_tick(session: Any) -> None:
    st = getattr(session, "espionage", None)
    if not isinstance(st, dict):
        st = _state(session)
    cur = _cur(session)
    if int(st.get("_last_tick", -1)) == cur:
        return
    st["_last_tick"] = cur
    # Infamy fades about 40% a year.
    if st.get("infamy"):
        st["infamy"] = round(float(st["infamy"]) * 0.9986, 4)
        if st["infamy"] < 0.005:
            st["infamy"] = 0.0
    for key in ("leverage", "grudges", "squeezed_by"):
        d = st.get(key) or {}
        for tid in [t for t, v in d.items() if int(v.get("until") or 0) < cur or (key == "leverage" and int(v.get("uses_left") or 0) <= 0)]:
            d.pop(tid, None)
            _bump(st)
    _resolve_op(session)
    for pb in list(st.get("pending_blowback") or []):
        if cur >= int(pb["day"]):
            st["pending_blowback"].remove(pb)
            if _rng("blowback", _sid(session), pb["team_id"], pb["day"]).random() < float(pb["p"]):
                _caught(session, pb["team_id"], pb.get("asset") or "investigator", why="the GM you squeezed went to the commissioner")
    sc = st.get("scheme")
    phase = str(getattr(session, "phase", "") or "").lower()
    if sc is None:
        if cur >= int(st.get("scheme_cooldown", 0)) and phase in ("regular", "preseason", "offseason", "playoffs"):
            r = _rng("scheme", _sid(session), cur)
            p = float(blackmail_odds(session)["daily"])
            if r.random() < p:
                _start_scheme(session, r)
    elif sc.get("stage") == "brewing" and cur >= int(sc.get("call_at") or 0):
        still_secret = sc.get("kind") != "trade_demand" or bool(_secret_trade_demand(session))
        if _team(session, sc["team_id"]) is None or not still_secret:
            _end_scheme(st, cur, cooldown=60)  # the secret got out on its own: no leverage left
        else:
            _spring_hook(session, sc)
        _bump(st)
    elif sc.get("stage") == "grooming" and cur >= int(sc.get("next") or 0):
        if _team(session, sc["team_id"]) is None:
            st["scheme"] = None
        elif len(sc["deposits"]) >= int(sc.get("hook_at") or 6):
            _spring_hook(session, sc)
        else:
            _scheme_deposit(session, sc)
        _bump(st)
    _maybe_ai_plot(session)
    _resolve_ai_plots(session)


def _end_scheme(st: Dict[str, Any], cur: int, cooldown: int = 240) -> None:
    sc = st.get("scheme")
    if sc:
        st.setdefault("past_schemes", []).append({k: sc.get(k) for k in ("team_name", "gm", "total", "stage", "start")})
    st["scheme"] = None
    st["scheme_cooldown"] = cur + cooldown


def _clawback(session: Any, amount: float) -> None:
    _charge(session, amount, "Funds returned")


def resolve_decision(session: Any, d: Dict[str, Any], cid: str) -> Dict[str, Any]:
    st = _state(session)
    kind = str(d.get("kind") or "")
    cur = _cur(session)
    tid = str(d.get("team_id") or "")
    team = _team(session, tid)
    gm = gm_name(session, team) if team is not None else "the GM"
    out: Dict[str, Any] = {}
    if kind == "espionage_dirt":
        if cid in APPROACHES:
            lab, _b, disc, extra, days, uses = APPROACHES[cid]
            st.setdefault("leverage", {})[tid] = {"mult": round(1 - disc, 3), "until": cur + days, "uses_left": uses,
                                                  "asset": d.get("asset"), "leak_p": 0.04 if cid == "nudge" else 0.10, "approach": cid}
            p = min(0.7, float(d.get("catch") or 0.1) * 0.5 + extra)
            st.setdefault("pending_blowback", []).append({"team_id": tid, "day": cur + 20, "p": p, "asset": d.get("asset")})
            out = {"leverage": f"{int(disc*100)}% off {gm}'s players"}
    elif kind == "espionage_caught":
        r = _rng("caught_resp", _sid(session), d.get("id"), cid)
        if cid == "deny":
            if r.random() < 0.5:
                _add_infamy(session, 0.08)
                san = _sanction(session, _uid(session), "TAMPERING", (2.0, 4.0), (0.0, 0.0), 2, r)
                out = {"sanction": _sanction_line(san)}
                _story(session, "League proves the spying case", f"The commissioner hit your club with {_sanction_line(san)}.", heat=85)
        elif cid == "apologize":
            san = _sanction(session, _uid(session), "TAMPERING", (0.75, 1.5), (0.0, 0.0), None, r)
            st["infamy"] = round(max(0.0, float(st.get("infamy") or 0) - 0.08), 3)
            out = {"sanction": _sanction_line(san)}
        elif cid == "scapegoat":
            st["infamy"] = round(max(0.0, float(st.get("infamy") or 0) - 0.04), 3)
            s = _scouting(session)
            s["scout_reputation"] = max(0.0, float(s.get("scout_reputation") or 50) - 12)
    elif kind == "espionage_found":
        sc = st.get("scheme") or {}
        total = float(sc.get("total") or 0)
        if cid == "report":
            _clawback(session, total)
            r = _rng("report", _sid(session), tid, cur)
            san = _sanction(session, tid, "TAMPERING", (1.5, 4.0), (1.0, 3.0), 2 if r.random() < 0.6 else None, r)
            _story(session, f"{sc.get('team_name', 'Rival')} punished for bribery scheme",
                   f"The league found the {sc.get('team_name')} funnelled money into a rival's budget to compromise its GM. Penalty: {_sanction_line(san)}.", team_id=tid, heat=85)
            st["infamy"] = round(max(0.0, float(st.get("infamy") or 0) - 0.05), 3)
            out = {"sanction": _sanction_line(san)}
        elif cid == "flip":
            st.setdefault("leverage", {})[tid] = {"mult": 0.80, "until": cur + 90, "uses_left": 3, "asset": "insider", "leak_p": 0.08, "approach": "flip"}
            st.setdefault("pending_blowback", []).append({"team_id": tid, "day": cur + 30, "p": 0.18, "asset": "insider"})
            if sc:
                sc["kept"] = True
        else:
            _clawback(session, total)
        _end_scheme(st, cur)
    elif kind == "espionage_offer":
        sc = st.get("scheme") or {}
        if cid == "decline" or not sc:
            _end_scheme(st, cur, cooldown=180)
            out = {"declined": True}
        else:
            sc["stage"] = "grooming"
            _scheme_deposit(session, sc)
            if cid == "trace":
                if _budget_left(session) >= AUDIT_COST:
                    _charge(session, AUDIT_COST, "Forensic accounting")
                    st["last_audit"] = cur
                total = int(sc["total"])
                sc["stage"] = "detected"
                sc["detected"] = True
                _decision(session, f"espionage_found_{sc['start']}", "espionage_found", f"The fund belongs to the {sc['team_name']}",
                          f"Your accountants followed the ${total:,.0f}: the 'North Shore Hockey Fund' is a shell company run out of {sc['gm']}'s office. "
                          f"He was setting you up to be blackmailed. Now you know before he calls.",
                          [{"id": "report", "label": "Report him to the league", "effect_summary": "He's sanctioned. You hand the money back."},
                           {"id": "flip", "label": "Turn it on him", "effect_summary": "Keep it quiet, keep the money, and now you have leverage on him."},
                           {"id": "return", "label": "Send it back quietly", "effect_summary": "The money goes back. Nobody ever talks about it."}],
                          team_id=sc["team_id"])
            out = {"deposit": int(sc.get("total") or 0)}
    elif kind == "espionage_hook" and (d.get("scheme_kind") or (st.get("scheme") or {}).get("kind")) == "trade_demand":
        sc = st.get("scheme") or {}
        hook = sc.get("hook") or {}
        name = sc.get("player_name") or "the player"
        if cid == "comply":
            done = _force_trade(session, tid, hook) if hook.get("player_id") else False
            if not done:
                _charge(session, 750_000, "Community fund donation")
            st.setdefault("squeezed_by", {})[tid] = {"in_mult": 0.85, "until": cur + 120}
            out = {"traded": bool(done), "player": name}
        elif cid == "refuse":
            _leak_trade_demand(session, sc.get("player_id") or "", on_your_terms=False)
            me = _team_name(_team(session, _uid(session)))
            _story(session, f"{name} wants out of {me}",
                   f"Sources say {name} asked for a trade weeks ago and the {me} kept it quiet. Every GM now knows they have to move him.", heat=88)
            st.setdefault("grudges", {})[tid] = {"mult": 1.15, "until": cur + 180}
            out = {"leaked": name}
        elif cid == "confess":
            _leak_trade_demand(session, sc.get("player_id") or "", on_your_terms=True)
            r = _rng("tamper_report", _sid(session), tid, cur)
            if r.random() < 0.6:
                san = _sanction(session, tid, "TAMPERING", (1.0, 3.0), (0.0, 1.0), None, r)
                _story(session, f"{sc.get('team_name', 'Rival')} fined for tampering",
                       f"The league found {sc.get('gm')} pumped {name}'s agent for inside information. Penalty: {_sanction_line(san)}.", team_id=tid, heat=80)
                out = {"sanction": _sanction_line(san)}
            else:
                _story(session, f"{name} trade request made public",
                       f"The club confirmed {name} has asked for a trade. A tampering complaint against the {sc.get('team_name')} went nowhere.", heat=70)
                out = {"sanction": None}
        _end_scheme(st, cur)
    elif kind == "espionage_hook" and (d.get("scheme_kind") or (st.get("scheme") or {}).get("kind")) == "spy_contractor":
        sc = st.get("scheme") or {}
        job = sc.get("job") or {}
        ask = float(sc.get("ask") or 300_000)
        target_tid = str(job.get("team_id") or tid)
        asset_key = next((k for k, v in ASSETS.items() if v[0] == job.get("asset")), "investigator")
        r = _rng("contractor", _sid(session), target_tid, cur, cid)
        if cid == "comply":
            _charge(session, ask, "Consulting fee")
            if r.random() < 0.25:  # some people always come back
                hist = st.get("history") or []
                if hist:
                    hist[-1]["turned"] = False
            out = {"paid": int(ask)}
        elif cid == "refuse":
            if r.random() < 0.5:
                _caught(session, target_tid, asset_key, why="the contractor you hired sold you out")
                out = {"caught": True}
            else:
                out = {"caught": False}
        elif cid == "confess":
            _add_infamy(session, 0.10)
            san = _sanction(session, _uid(session), "TAMPERING", (0.5, 1.25), (0.0, 0.0), None, r)
            st.setdefault("grudges", {})[target_tid] = {"mult": 1.15, "until": cur + 180}
            _story(session, "GM comes clean about spying",
                   f"Your club admitted hiring a contractor to watch {job.get('gm') or 'a rival GM'}. Penalty: {_sanction_line(san)}. The contractor is facing charges.", heat=75)
            out = {"sanction": _sanction_line(san)}
        _end_scheme(st, cur)
    elif kind == "espionage_hook":
        sc = st.get("scheme") or {}
        total = float(sc.get("total") or 0)
        hook = sc.get("hook") or {}
        if cid == "comply":
            done = _force_trade(session, tid, hook)
            if not done:
                _charge(session, total * 2, "Settlement")
            st.setdefault("squeezed_by", {})[tid] = {"in_mult": 0.82, "until": cur + 120}
            out = {"traded": bool(done), "player": hook.get("player_name")}
        elif cid == "refuse":
            _clawback(session, total)
            _add_infamy(session, 0.22)
            me = _team_name(_team(session, _uid(session)))
            r = _rng("leak", _sid(session), tid, cur)
            msg = f"Documents show the {me} GM accepted ${total:,.0f} from the {sc.get('team_name')} through a shell company."
            if r.random() < 0.5:
                san = _sanction(session, _uid(session), "UNDER_TABLE_PAYMENTS", (1.0, 3.0), (0.0, 1.5), None, r)
                msg += f" The league fined your club: {_sanction_line(san)}."
            _story(session, f"{me} GM took secret money from a rival", msg, heat=90)
            st.setdefault("grudges", {})[tid] = {"mult": 1.25, "until": cur + 240}
        elif cid == "confess":
            _clawback(session, total)
            _add_infamy(session, 0.06)
            r = _rng("confess", _sid(session), tid, cur)
            san = _sanction(session, tid, "TAMPERING", (2.0, 5.0), (1.5, 4.0), 1 if r.random() < 0.5 else 2, r)
            _story(session, f"{sc.get('team_name', 'Rival')} caught trying to blackmail a GM",
                   f"You walked the receipts into the commissioner's office. The {sc.get('team_name')} got {_sanction_line(san)}.", team_id=tid, heat=88)
            out = {"sanction": _sanction_line(san)}
        _end_scheme(st, cur)
    _bump(st)
    _invalidate(session)
    return out


def _force_trade(session: Any, tid: str, hook: Dict[str, Any]) -> bool:
    uid = _uid(session)
    if not hook.get("player_id"):
        return False
    assets: Dict[str, List[Dict[str, Any]]] = {tid: [{"type": "player", "id": hook["player_id"], "team": uid}]}
    if hook.get("junk_id"):
        assets[uid] = [{"type": "player", "id": hook["junk_id"], "team": tid}]
    else:
        assets[uid] = []
    from app.sim_engine.trades.trade_evaluator import package_signature
    from services.trade_service import execute_franchise_trade

    tries = [assets]
    if assets.get(uid):
        tries.append({tid: assets[tid], uid: []})  # roster/cap trouble taking his player back: just take yours
    for pkg in tries:
        try:
            offers = dict(getattr(session, "_desperate_offers", None) or {})
            offers[package_signature(pkg)] = _cur(session) + 1
            session._desperate_offers = offers
            execute_franchise_trade(session, assets_by_team=pkg)
            return True
        except Exception as e:  # noqa: BLE001
            hook["error"] = str(e)[:200]
            _log.debug("forced trade failed", exc_info=True)
    return False
