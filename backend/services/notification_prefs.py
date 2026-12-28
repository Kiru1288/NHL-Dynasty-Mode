"""GM alert settings: pop-up, ticker or off — for everything, or per kind of alert.

Applied to ``session.pending_ui_popups`` before the sim checks for interruptions and before
the state goes to the UI. A muted pop-up never stops a sim. Ticker items go to
``session.notification_ticker`` (newest last) for the scrolling bar. Things the GM has to
answer (trade demands, retirement talks, permissions, deaths, game-over plots) always show.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

LEVELS = ("popup", "ticker", "off")
CATEGORIES: List[Dict[str, Any]] = [
    # Offers made TO you always pop up and stop the sim (they're answered the day they arrive),
    # so this setting only covers price-drop tips on other clubs' players.
    {"key": "trade_calls", "label": "Trade opportunities", "hint": "Another club's player whose price just dropped (offers to you always pop up)"},
    {"key": "my_team", "important": True, "label": "Your team", "hint": "Injuries, news, milestones and contract news about your own players"},
    {"key": "morale", "important": True, "label": "Player morale", "hint": "One of your players turns unhappy, slides fast or bounces back; the room sours."},
    {"key": "league", "important": True, "label": "League Wire", "hint": "Weekly digest of trades, big extensions, long injuries and standings, plus stars hurt anywhere."},
    {"key": "trade_wire", "label": "League trades", "hint": "Deals between other clubs"},
    {"key": "waivers", "label": "Waivers", "hint": "Players placed on or claimed off waivers"},
    {"key": "injuries", "label": "Injuries", "hint": "Who's hurt and for how long"},
    {"key": "contracts", "label": "Contracts & signings", "hint": "Extensions, signings, holdouts"},
    {"key": "milestones", "label": "Milestones & records", "hint": "Career marks, hat tricks, records, awards"},
    {"key": "games", "label": "Big games", "hint": "Showcase games and tournament updates"},
    {"key": "storylines", "label": "Storylines & news", "hint": "Locker room, media and league news"},
]
CAT_KEYS = [c["key"] for c in CATEGORIES]
# Flagged "important" in the UI. They follow the master switch like everything else
# (All = Off means off); set the category itself to keep it popping up.
IMPORTANT_CATS = ("my_team", "morale", "league")
_MINE_FROM = ("injuries", "storylines", "milestones", "contracts")


def _is_mine(session: Any, pop: Dict[str, Any]) -> bool:
    """News about the user's own club (his injuries, his players' stories)."""
    uid = str(getattr(session, "user_team_id", "") or "")
    if not uid:
        return False
    if pop.get("is_user_team") is True or str(pop.get("team_id") or "") == uid:
        return True
    pid = str(pop.get("player_id") or "")
    if not pid:
        return False
    team = (getattr(session, "team_by_id", None) or {}).get(uid)
    for attr in ("roster", "ahl_roster"):
        for p in list(getattr(team, attr, None) or []):
            if str(getattr(p, "id", "")) == pid:
                return True
    return False


def category_for(session: Any, pop: Dict[str, Any]) -> str:
    cat = classify(pop)
    if cat in _MINE_FROM and _is_mine(session, pop):
        return "my_team"
    return cat
TICKER_MAX = 60


#: v2: settings are per save and start ON. (v1 kept one global file, so a single "off"
#: silently became every franchise's default.)
PREFS_VERSION = 2


def defaults() -> Dict[str, Any]:
    return {"mode": "popup", "cats": {}, "v": PREFS_VERSION}


_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "saves", "alert_prefs.json")
_CACHE: Dict[str, Any] = {"mtime": None, "value": None}


def _read_global() -> Optional[Dict[str, Any]]:
    try:
        mt = os.path.getmtime(_PATH)
    except OSError:
        return None
    if _CACHE["mtime"] == mt and isinstance(_CACHE["value"], dict):
        return dict(_CACHE["value"], cats=dict(_CACHE["value"].get("cats") or {}))
    try:
        with open(_PATH, "r", encoding="utf-8") as fh:
            v = json.load(fh)
    except Exception:
        return None
    if not isinstance(v, dict):
        return None
    _CACHE.update({"mtime": mt, "value": v})
    return dict(v, cats=dict(v.get("cats") or {}))


def _write_global(p: Dict[str, Any]) -> None:
    try:
        os.makedirs(os.path.dirname(_PATH), exist_ok=True)
        with open(_PATH, "w", encoding="utf-8") as fh:
            json.dump({"mode": p.get("mode", "popup"), "cats": dict(p.get("cats") or {})}, fh)
    except Exception:
        pass


def prefs(session: Any) -> Dict[str, Any]:
    """Alert settings for this save. A new franchise starts with alerts ON; settings saved
    before v2 (inherited from the old global file) reset once to the default."""
    p = getattr(session, "notification_prefs", None)
    if not isinstance(p, dict) or int(p.get("v") or 0) < PREFS_VERSION:
        p = defaults()
        try:
            session.notification_prefs = dict(p, cats={})
        except Exception:
            pass
    p = dict(p, cats=dict(p.get("cats") or {}))
    p.setdefault("mode", "popup")
    return p


def set_prefs(session: Any, mode: Any = None, cats: Any = None, call_ups: Any = None) -> Dict[str, Any]:
    p = prefs(session)
    if call_ups in ("ask", "auto"):
        session.call_up_policy = call_ups
    if mode in LEVELS:
        p["mode"] = mode
    if isinstance(cats, dict):
        for k, v in cats.items():
            if k in CAT_KEYS:
                if v in LEVELS:
                    p["cats"][k] = v
                elif v in (None, "", "inherit"):
                    p["cats"].pop(k, None)
    p["v"] = PREFS_VERSION
    session.notification_prefs = p
    apply(session)
    return payload(session)


def _txt(p: Dict[str, Any]) -> str:
    return " ".join(str(p.get(k) or "") for k in ("kind", "presentation_type", "source_label", "title", "headline")).lower()


def classify(p: Dict[str, Any]) -> str:
    pt = str(p.get("presentation_type") or "").lower()
    kind = str(p.get("kind") or "").lower()
    t = _txt(p)
    # A death is always announced, whatever the settings ("X has died" matched nothing here,
    # so with alerts off the league announcement was silently dropped).
    if kind in ("player_death", "obituary") or str(p.get("theme") or "") == "obituary" or " has died" in t:
        return "critical"
    # A storyline decision waits on the Storylines desk; the pop-up is only a heads-up, so it
    # follows the settings instead of always stopping the sim.
    if kind == "storyline" and p.get("requires_decision") and not p.get("requires_action"):
        return "my_team"
    if (pt.startswith("trade_demand") or kind in ("fa_decision", "wjc_loan_permission", "cap_plot_game_over", "disaster_draft")
            or "retirement_decision" in t or "mourning" in t or "passed away" in t or p.get("requires_action")
            or p.get("death") or p.get("cap_plot")):
        return "critical"
    # A trade offer to you, or an injury that needs a replacement today, must be answered
    # the same day: never muted, never moved to the ticker.
    if p.get("trade_offer") or pt == "trade_call" or p.get("requires_decision"):
        return "critical"
    # A player asking to meet needs an answer (it sits in Storylines until it expires).
    if kind == "player_meeting" or "meeting request" in t:
        return "critical"
    if p.get("morale_alert"):
        return "morale"
    if p.get("league_wire"):
        return "league"
    if pt == "trade_opportunity":
        return "trade_calls"
    if kind == "waiver" or any(isinstance(a, dict) and str(a.get("id") or "") == "waiver_claim" for a in (p.get("actions") or [])):
        return "waivers"
    if "trade" in pt or kind == "trade" or "trade wire" in t or "blockbuster" in t:
        return "trade_wire"
    if "injur" in t or p.get("injury"):
        return "injuries"
    if any(w in t for w in ("contract", "extension", "signing", "signs", "holdout", "re-sign", "free agent")):
        return "contracts"
    if any(w in t for w in ("milestone", "record", "hat trick", "award", "trophy", "career")):
        return "milestones"
    if kind == "showcase_game" or p.get("wjc_live") or "tournament" in t:
        return "games"
    return "storylines"


def is_trade_call(pop: Optional[Dict[str, Any]]) -> bool:
    """A CPU club phoning in an offer to YOU (expires in days, needs an answer)."""
    if not isinstance(pop, dict):
        return False
    kind = str(pop.get("kind") or "").lower()
    return bool(
        pop.get("trade_offer")
        or str(pop.get("presentation_type") or "").lower() == "trade_call"
        or kind in ("trade_offer", "inbound_trade_offer", "trade_call")
    )


def hard_block(pop: Dict[str, Any]) -> bool:
    """The few things the game cannot continue without: these pop up even with alerts off.

    Incoming trade calls count: an offer to you is answered the day it's made (it
    expires in a few days). With alerts off they used to drop to the ticker, so a
    bulk sim never stopped for them and every call piled up in the Trade Hub until
    the sim ended.
    """
    kind = str(pop.get("kind") or "").lower()
    return bool(
        kind in ("cap_plot_game_over", "disaster_draft")
        or pop.get("cap_plot")
        or pop.get("requires_action")
        or is_trade_call(pop)
    )


def level_for(session: Any, cat: str, pop: Optional[Dict[str, Any]] = None) -> str:
    p = prefs(session)
    if cat == "inbound_trade_calls" or is_trade_call(pop):
        return "popup"
    if isinstance(pop, dict) and pop.get("user_action_result"):
        # The result of a move the GM just made himself (his own player on waivers,
        # cleared or claimed) is never muted.
        return "popup"
    if cat in ("critical",):
        # Alerts OFF means off: same-day items go to the ticker and wait on their own desk
        # (trade offers in Trade Hub, meetings and decisions in Storylines).
        if p.get("mode") == "off" and not (pop is not None and hard_block(pop)):
            return "ticker"
        return "popup"
    return str(p["cats"].get(cat) or p.get("mode") or "popup")


def apply(session: Any) -> None:
    """Move muted pop-ups to the ticker (or drop them). Cheap; safe to call often."""
    pend = list(getattr(session, "pending_ui_popups", None) or [])
    if not pend:
        return
    p = prefs(session)
    if p.get("mode") == "popup" and not p.get("cats"):
        return
    keep: List[Dict[str, Any]] = []
    ticker = list(getattr(session, "notification_ticker", None) or [])
    seen = {str(t.get("id")) for t in ticker}
    changed = False
    for pop in pend:
        if not isinstance(pop, dict):
            keep.append(pop)
            continue
        cat = category_for(session, pop)
        lvl = level_for(session, cat, pop)
        if lvl == "popup":
            keep.append(pop)
            continue
        changed = True
        if lvl == "ticker" and str(pop.get("id")) not in seen:
            ticker.append({
                "id": str(pop.get("id") or ""),
                "cat": cat,
                "source": str(pop.get("source_label") or pop.get("title") or "").strip(),
                "headline": str(pop.get("headline") or pop.get("title") or pop.get("summary") or "").strip()[:180],
                "iso": str(pop.get("calendar_iso") or ""),
                "team_abbr": str(pop.get("team_abbr") or ""),
            })
    if changed:
        session.pending_ui_popups = keep
        session.notification_ticker = ticker[-TICKER_MAX:]


def payload(session: Any) -> Dict[str, Any]:
    p = prefs(session)
    return {"ok": True, "call_ups": str(getattr(session, "call_up_policy", "") or "ask"), "mode": p["mode"], "cats": dict(p["cats"]), "categories": CATEGORIES, "levels": list(LEVELS),
            "ticker": list(getattr(session, "notification_ticker", None) or [])[-TICKER_MAX:]}
