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
CATEGORIES: List[Dict[str, str]] = [
    {"key": "trade_calls", "label": "Trade calls to you", "hint": "CPU clubs phoning with offers"},
    {"key": "trade_wire", "label": "League trades", "hint": "Deals between other clubs"},
    {"key": "waivers", "label": "Waivers", "hint": "Players placed on or claimed off waivers"},
    {"key": "injuries", "label": "Injuries", "hint": "Who's hurt and for how long"},
    {"key": "contracts", "label": "Contracts & signings", "hint": "Extensions, signings, holdouts"},
    {"key": "milestones", "label": "Milestones & records", "hint": "Career marks, hat tricks, records, awards"},
    {"key": "games", "label": "Big games", "hint": "Showcase games and tournament updates"},
    {"key": "storylines", "label": "Storylines & news", "hint": "Locker room, media and league news"},
]
CAT_KEYS = [c["key"] for c in CATEGORIES]
TICKER_MAX = 60


def defaults() -> Dict[str, Any]:
    return {"mode": "popup", "cats": {}}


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
    """Alert settings are the player's, not the save's: kept in saves/alert_prefs.json so they
    survive server restarts, reloaded saves and new franchises."""
    p = _read_global()
    if p is None:
        p = getattr(session, "notification_prefs", None)
        p = dict(p) if isinstance(p, dict) else defaults()
    p.setdefault("mode", "popup")
    p.setdefault("cats", {})
    return p


def set_prefs(session: Any, mode: Any = None, cats: Any = None) -> Dict[str, Any]:
    p = prefs(session)
    if mode in LEVELS:
        p["mode"] = mode
    if isinstance(cats, dict):
        for k, v in cats.items():
            if k in CAT_KEYS:
                if v in LEVELS:
                    p["cats"][k] = v
                elif v in (None, "", "inherit"):
                    p["cats"].pop(k, None)
    session.notification_prefs = p
    _write_global(p)
    apply(session)
    return payload(session)


def _txt(p: Dict[str, Any]) -> str:
    return " ".join(str(p.get(k) or "") for k in ("kind", "presentation_type", "source_label", "title", "headline")).lower()


def classify(p: Dict[str, Any]) -> str:
    pt = str(p.get("presentation_type") or "").lower()
    kind = str(p.get("kind") or "").lower()
    t = _txt(p)
    if (pt.startswith("trade_demand") or kind in ("fa_decision", "wjc_loan_permission", "cap_plot_game_over", "disaster_draft")
            or "retirement_decision" in t or "mourning" in t or "passed away" in t or p.get("requires_action")
            or p.get("death") or p.get("cap_plot")):
        return "critical"
    if p.get("trade_offer") or pt == "trade_call" or pt == "trade_opportunity":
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


def level_for(session: Any, cat: str) -> str:
    if cat == "critical":
        return "popup"
    p = prefs(session)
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
        cat = classify(pop)
        lvl = level_for(session, cat)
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
    return {"ok": True, "mode": p["mode"], "cats": dict(p["cats"]), "categories": CATEGORIES, "levels": list(LEVELS),
            "ticker": list(getattr(session, "notification_ticker", None) or [])[-TICKER_MAX:]}
