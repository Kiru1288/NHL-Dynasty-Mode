"""Outdoor games: Winter Classic, Heritage Classic, Stadium Series, plus the jersey-release cycle.

Each season three real schedule slots are promoted to outdoor games. The league picks
matchups by market, rivalry and buzz (Heritage needs two Canadian clubs). The calendar
moves its markers to the real date and shows the matchup. When the user's club is picked,
they get a popup asking them to design the special jersey in the Design Studio.

Outdoor games count more than a normal night. The winner gets a morale and OVR lift for
the rest of the season and the loser takes a hit. Fans react too.

Separately, about every four summers the club gets a jersey release and must design the
new set.
"""
from __future__ import annotations

import logging
import random
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

_log = logging.getLogger(__name__)

CANADIAN = {"TOR", "MTL", "OTT", "WPG", "CGY", "EDM", "VAN"}

# (key, title, month, day, rule)
EVENTS: List[Tuple[str, str, int, int, str]] = [
    ("winter_classic", "Winter Classic", 1, 1, "us_home"),
    ("heritage_classic", "Heritage Classic", 2, 18, "canada"),
    ("stadium_series", "Stadium Series", 2, 24, "us_home"),
]
EVENT_TAG = {"winter_classic": "winter_classic", "heritage_classic": "heritage_classic", "stadium_series": "stadium_series"}
ANCHOR_TYPE = {"winter_classic": "winter_classic", "heritage_classic": "heritage_classic", "stadium_series": "stadium_series"}

# Outdoor venues by host club.
VENUES: Dict[str, Tuple[str, int]] = {
    "ANA": ("Angel Stadium", 44000), "BOS": ("Fenway Park", 39000), "BUF": ("Highmark Stadium", 62000),
    "CGY": ("McMahon Stadium", 40000), "CAR": ("Carter-Finley Stadium", 56000), "CHI": ("Wrigley Field", 40000),
    "COL": ("Coors Field", 50000), "CBJ": ("Ohio Stadium", 94000), "DAL": ("Cotton Bowl", 85000),
    "DET": ("Comerica Park", 41000), "EDM": ("Commonwealth Stadium", 56000), "FLA": ("loanDepot park", 36000),
    "LAK": ("Dodger Stadium", 54000), "MIN": ("Target Field", 38000), "MTL": ("Stade Olympique", 56000),
    "NSH": ("Nissan Stadium", 68000), "NJD": ("MetLife Stadium", 70000), "NYI": ("Citi Field", 41000),
    "NYR": ("Yankee Stadium", 46000), "OTT": ("TD Place Stadium", 33000), "PHI": ("Lincoln Financial Field", 67000),
    "PIT": ("Acrisure Stadium", 67000), "SJS": ("Levi's Stadium", 69000), "SEA": ("T-Mobile Park", 47000),
    "STL": ("Busch Stadium", 46000), "TBL": ("Raymond James Stadium", 65000), "TOR": ("BMO Field", 40000),
    "UTA": ("Rice-Eccles Stadium", 51000), "VAN": ("BC Place", 54000), "VGK": ("Allegiant Stadium", 65000),
    "WSH": ("Nationals Park", 41000), "WPG": ("IG Field", 33000),
}
BIG_MARKET = {"NYR", "BOS", "CHI", "DET", "PHI", "PIT", "TOR", "MTL", "LAK", "NJD", "WSH", "EDM", "VAN"}
RIVALS = {
    frozenset(x) for x in (
        ("BOS", "MTL"), ("TOR", "MTL"), ("TOR", "OTT"), ("EDM", "CGY"), ("NYR", "NYI"), ("NYR", "NJD"),
        ("PIT", "PHI"), ("CHI", "DET"), ("CHI", "STL"), ("BOS", "TOR"), ("WSH", "PIT"), ("LAK", "ANA"),
        ("VAN", "EDM"), ("WPG", "MIN"), ("COL", "DET"), ("TBL", "FLA"), ("BUF", "TOR"), ("DAL", "STL"),
    )
}


# ------------------------------------------------------------------ helpers
def _uid(s: Any) -> str:
    return str(getattr(s, "user_team_id", "") or "")


def _teams(s: Any) -> Dict[str, Any]:
    return dict(getattr(s, "team_by_id", None) or {})


def _abbr(t: Any) -> str:
    return str(getattr(t, "abbr", None) or getattr(t, "abbreviation", None) or "").upper()


def _tname(t: Any) -> str:
    city = str(getattr(t, "city", "") or "")
    name = str(getattr(t, "name", "") or "")
    return (city + " " + name).strip() if city and city not in name else name or _abbr(t)


def _cal(s: Any) -> List[Dict[str, Any]]:
    return list(getattr(s, "nhl_calendar", None) or [])


def _cur(s: Any) -> int:
    return int(getattr(s, "calendar_cursor", 0) or 0)


def _today_iso(s: Any) -> str:
    cal = _cal(s)
    c = _cur(s)
    if 0 <= c < len(cal):
        return str((cal[c] or {}).get("iso") or "")
    return ""


def _season(s: Any) -> int:
    return int(getattr(s, "season_calendar_year", 2025) or 2025)


def _iso_for_day(s: Any, day: int) -> str:
    cal = _cal(s)
    if 0 <= day < len(cal):
        return str((cal[day] or {}).get("iso") or "")
    return ""


def _day_for_iso(s: Any, iso: str) -> int:
    for i, d in enumerate(_cal(s)):
        if str((d or {}).get("iso") or "") == iso:
            return i
    return -1


def _state(s: Any) -> Dict[str, Any]:
    st = getattr(s, "_outdoor_games", None)
    if not isinstance(st, dict):
        st = {"season": None, "events": [], "history": [], "picked_years": {}, "jersey": {}}
        s._outdoor_games = st
    st.setdefault("history", [])
    st.setdefault("picked_years", {})
    st.setdefault("jersey", {})
    return st


def _notify(s: Any, title: str, text: str) -> None:
    notes = list(getattr(s, "notifications", None) or [])
    notes.append({"title": title, "headline": title, "text": text, "body": text, "source": "outdoor_games",
                  "calendar_iso": _today_iso(s), "day": _cur(s)})
    s.notifications = notes[-180:]


def _wire(s: Any, title: str, text: str, team_id: str = "") -> None:
    wire = list(getattr(s, "storyline_wire", None) or [])
    wire.append({"type": "outdoor_game", "headline": title, "body": text, "team_id": team_id,
                 "calendar_iso": _today_iso(s), "day": _cur(s)})
    s.storyline_wire = wire[-300:]


def _popup(s: Any, key: str, payload: Dict[str, Any]) -> None:
    try:
        from services.franchise_sim import _append_showcase_popup

        _append_showcase_popup(s, key, payload)
    except Exception:
        _log.debug("outdoor popup failed", exc_info=True)


def _team_strength(s: Any, tid: str) -> float:
    rows = getattr(s, "standings", None)
    try:
        if isinstance(rows, dict):
            r = rows.get(tid) or {}
            gp = max(1, int(r.get("gp") or r.get("games_played") or 0))
            return float(r.get("points") or r.get("pts") or 0) / (2.0 * gp)
    except Exception:
        pass
    return 0.5


# ------------------------------------------------------------------ selection
def _pick_events(s: Any) -> List[Dict[str, Any]]:
    sy = _season(s)
    st = _state(s)
    teams = _teams(s)
    uid = _uid(s)
    rng = random.Random(hash((str(getattr(s, "session_id", "")), sy, "outdoor")) & 0x7FFFFFFF)
    used: set = set()
    out: List[Dict[str, Any]] = []
    schedule = list(getattr(s, "schedule", None) or [])
    for key, title, m, d, rule in EVENTS:
        target = date(sy + (1 if m < 9 else 0), m, d).isoformat()
        tday = _day_for_iso(s, target)
        if tday < 0:
            continue
        cands: List[Tuple[float, Any]] = []
        for slot in schedule:
            if getattr(slot, "is_playoff", False):
                continue
            day = int(getattr(slot, "day", -1))
            if abs(day - tday) > 4 or day <= _cur(s):
                continue
            h, a = str(slot.home_id), str(slot.away_id)
            if h in used or a in used:
                continue
            th, ta = teams.get(h), teams.get(a)
            if th is None or ta is None:
                continue
            ha, aa = _abbr(th), _abbr(ta)
            if rule == "canada" and not (ha in CANADIAN and aa in CANADIAN):
                continue
            if rule == "us_home" and ha in CANADIAN:
                continue
            # The design task is the host's stadium. The user's club is only picked
            # when they are at home, so they never design another team's building.
            if uid and uid in (h, a) and h != uid:
                continue
            w = 1.0 + 2.0 * (abs(day - tday) == 0)
            w += 1.5 * (ha in BIG_MARKET) + 1.0 * (aa in BIG_MARKET)
            w += 3.0 * (frozenset((ha, aa)) in RIVALS)
            w += 2.0 * (_team_strength(s, h) + _team_strength(s, a))
            # Clubs that hosted recently are less likely to host again.
            last = st["picked_years"].get(h)
            if last is not None and sy - int(last) < 4:
                w *= 0.25
            if uid in (h, a):
                gap = sy - int(st["picked_years"].get(uid, sy - 6))
                w *= 2.0 + min(4.0, gap * 0.6)
            cands.append((w, slot))
        if not cands:
            continue
        tot = sum(w for w, _ in cands)
        r = rng.random() * tot
        pick = cands[-1][1]
        for w, slot in cands:
            r -= w
            if r <= 0:
                pick = slot
                break
        h, a = str(pick.home_id), str(pick.away_id)
        used.update((h, a))
        th, ta = teams[h], teams[a]
        venue, cap = VENUES.get(_abbr(th), (f"{getattr(th, 'city', '') or _abbr(th)} Stadium", 45000))
        day = int(pick.day)
        out.append({
            "key": key, "title": title, "season": sy, "day": day, "iso": _iso_for_day(s, day) or target,
            "home_id": h, "away_id": a,
            "home": {"id": h, "abbr": _abbr(th), "name": _tname(th)},
            "away": {"id": a, "abbr": _abbr(ta), "name": _tname(ta)},
            "venue": venue, "capacity": cap,
            "attendance": int(cap * rng.uniform(0.93, 1.0)),
            "user_involved": uid in (h, a),
            "rivalry": frozenset((_abbr(th), _abbr(ta))) in RIVALS,
            "status": "scheduled", "result": None,
        })
    return out


def _retag_calendar(s: Any, events: List[Dict[str, Any]]) -> None:
    """Move day tags so the calendar icon sits on the real game day."""
    cal = getattr(s, "nhl_calendar", None)
    if not isinstance(cal, list):
        return
    for ev in events:
        tag = EVENT_TAG[ev["key"]]
        for i, d in enumerate(cal):
            if not isinstance(d, dict):
                continue
            tags = list(d.get("tags") or [])
            changed = False
            if tag in tags and i != ev["day"]:
                tags = [t for t in tags if t != tag]
                changed = True
            if i == ev["day"]:
                for t in (tag, "outdoor_game"):
                    if t not in tags:
                        tags.append(t)
                        changed = True
            if changed:
                d["tags"] = tags


def _user_hosts(s: Any, ev: Dict[str, Any]) -> bool:
    return bool(_uid(s)) and str(ev.get("home_id") or "") == _uid(s)


def _scrub_away_design_popups(s: Any) -> None:
    """Drop a jersey prompt for an outdoor night the user's club does not host."""
    hosted = {str(ev.get("key") or "") for ev in (_state(s).get("events") or []) if _user_hosts(s, ev)}
    pops = list(getattr(s, "pending_ui_popups", None) or [])
    kept = []
    for pop in pops:
        if isinstance(pop, dict) and pop.get("kind") == "outdoor_selected":
            if str(pop.get("design_slot") or "") not in hosted:
                continue
        kept.append(pop)
    if len(kept) != len(pops):
        s.pending_ui_popups = kept


def ensure_season(s: Any) -> Dict[str, Any]:
    st = _state(s)
    sy = _season(s)
    if st.get("season") == sy and st.get("events"):
        _scrub_away_design_popups(s)
        return st
    if not getattr(s, "schedule", None):
        return st
    events = _pick_events(s)
    if not events:
        return st
    st["season"] = sy
    st["events"] = events
    _retag_calendar(s, events)
    for ev in events:
        st["picked_years"][ev["home_id"]] = sy
        st["picked_years"][ev["away_id"]] = sy
    lines = [f"{ev['title']}: {ev['away']['abbr']} at {ev['home']['abbr']}, {ev['venue']} ({ev['iso']})" for ev in events]
    _notify(s, "Outdoor games announced", " · ".join(lines))
    _wire(s, "NHL unveils its outdoor slate", " · ".join(lines))
    for ev in events:
        if not _user_hosts(s, ev):
            continue
        opp = ev["away"]
        _popup(s, f"outdoor_pick:{ev['key']}:{sy}", {
            "kind": "outdoor_selected", "gm_alert": True, "theme": "success", "source_label": "League Office",
            "headline": f"You're hosting the {ev['title']}!",
            "summary": (f"Your club hosts {opp['name']} at {ev['venue']} on {ev['iso']}. "
                        f"That's your building. About {ev['capacity']:,} fans expected. "
                        f"The league wants a one-off {ev['title']} jersey in your colours. "
                        f"Press \"Design the {ev['title']} jersey\" below, or open Franchise Identity > Design Studio "
                        f"and pick \"{ev['title']}\" under Jersey set. "
                        "Win and the room rides the high all season; lose and it stings."),
            "how_to": [
                f"Press \"Design the {ev['title']} jersey\" below. It opens Franchise Identity on the Design Studio tab "
                "(from the office: Franchise Identity > Design Studio).",
                f"Under Jersey set, pick \"{ev['title']}\" (tagged \"You're in it\"). If it's empty, press \"Start this jersey\": "
                "it starts from a throwback template in your colours.",
                "Paint the panels, pick stripes, collar and numbers.",
                f"Press \"Apply to the franchise\" to save it. Your club wears it on {ev['iso']}.",
            ],
            "actions": [{"id": "open_design_studio", "label": f"Design the {ev['title']} jersey", "primary": True, "slot": ev["key"]}],
            "design_slot": ev["key"],
        })
    return st


# ------------------------------------------------------------------ calendar hooks
def overlay_for_day(s: Any, iso: str) -> Optional[Dict[str, Any]]:
    st = _state(s)
    for ev in st.get("events") or []:
        if ev.get("iso") == iso:
            return {"kind": ev["key"], "title": ev["title"], "home": ev["home"], "away": ev["away"],
                    "venue": ev["venue"], "outdoor": True, "result": ev.get("result")}
    return None


def decorate_markers(s: Any, markers: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    st = _state(s)
    by_type = {ANCHOR_TYPE[ev["key"]]: ev for ev in st.get("events") or [] if ev.get("season") == _season(s)}
    if not by_type:
        return markers
    out = []
    for mk in markers or []:
        ev = by_type.get(str(mk.get("type") or ""))
        if ev is None:
            out.append(mk)
            continue
        mk = dict(mk)
        mk["date"] = mk["calendar_iso"] = ev["iso"]
        mk["outdoor"] = True
        mk["tone"] = "outdoor"
        mk["icon"] = {"winter_classic": "❄", "heritage_classic": "✦", "stadium_series": "★"}.get(ev["key"], "★")
        mk["venue"] = ev["venue"]
        mk["home"], mk["away"] = ev["home"], ev["away"]
        mk["user_involved"] = ev["user_involved"]
        res = ev.get("result")
        tail = f" · {res['away_goals']}-{res['home_goals']}" if res else ""
        mk["headline"] = mk["title"] = f"{ev['title']}: {ev['away']['abbr']} @ {ev['home']['abbr']}{tail}"
        mk["summary"] = mk["description"] = f"Outdoors at {ev['venue']} · {ev['capacity']:,} capacity"
        out.append(mk)
    return out


# ------------------------------------------------------------------ results
def _find_result(s: Any, ev: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    for g in reversed(list(getattr(s, "game_results", None) or [])[-400:]):
        if not isinstance(g, dict):
            continue
        if str(g.get("home_id")) == ev["home_id"] and str(g.get("away_id")) == ev["away_id"]:
            if str(g.get("iso") or g.get("calendar_iso") or "") == ev["iso"] or int(g.get("day", -9)) == ev["day"]:
                return g
    return None


def _roster(t: Any) -> List[Any]:
    return [p for p in list(getattr(t, "roster", None) or []) if p is not None]


def _bump_morale(p: Any, delta: float) -> None:
    ps = getattr(p, "psych", None)
    if ps is None:
        return
    try:
        if isinstance(ps, dict):
            ps["morale"] = max(0.0, min(1.0, float(ps.get("morale", 0.7) or 0.7) + delta))
        elif hasattr(ps, "morale"):
            ps.morale = max(0.0, min(1.0, float(getattr(ps, "morale", 0.7) or 0.7) + delta))
    except Exception:
        pass


def _bump_fans(t: Any, pts: float) -> None:
    try:
        cur = float(getattr(t, "_fan_confidence", 0.5) or 0.5)
        t._fan_confidence = max(0.0, min(100.0, cur + pts)) if cur > 1.5 else max(0.0, min(1.0, cur + pts / 100.0))
    except Exception:
        pass


def _games_left(s: Any, tid: str) -> int:
    c = _cur(s)
    n = 0
    for slot in getattr(s, "schedule", None) or []:
        if not getattr(slot, "is_playoff", False) and int(slot.day) > c and tid in (str(slot.home_id), str(slot.away_id)):
            n += 1
    return max(5, n)


def _apply_result(s: Any, ev: Dict[str, Any], g: Dict[str, Any]) -> None:
    hg, ag = int(g.get("home_score", g.get("home_goals", 0)) or 0), int(g.get("away_score", g.get("away_goals", 0)) or 0)
    win_id = str(g.get("winner_id") or (ev["home_id"] if hg > ag else ev["away_id"]))
    lose_id = ev["away_id"] if win_id == ev["home_id"] else ev["home_id"]
    ot = bool(g.get("overtime") or g.get("ot") or g.get("shootout"))
    teams = _teams(s)
    swing = 1.35 if ev.get("rivalry") else 1.0
    try:
        from app.sim_engine.franchise.storyline_conduct import apply_temporary_ovr_modifier
    except Exception:
        apply_temporary_ovr_modifier = None  # type: ignore
    for tid, sign in ((win_id, 1), (lose_id, -1)):
        t = teams.get(tid)
        if t is None:
            continue
        left = _games_left(s, tid)
        amt = 1 if sign > 0 else (-1 if not ot else 0)
        for p in _roster(t):
            _bump_morale(p, sign * (0.07 if sign > 0 else 0.05) * swing * (0.6 if ot and sign < 0 else 1.0))
            if apply_temporary_ovr_modifier and amt:
                try:
                    apply_temporary_ovr_modifier(
                        p, source="OUTDOOR_GAME", amount=amt,
                        reason=f"{ev['title']} {'win: riding the high' if sign > 0 else 'loss: hangover'}",
                        duration_games=left, storyline_id=f"outdoor_{ev['key']}_{ev['season']}_{tid}",
                        cause_type="OUTDOOR_GAME", modifier_type="outdoor_game",
                    )
                except Exception:
                    pass
        _bump_fans(t, sign * 5 * swing)
        t._outdoor_effect = {"event": ev["key"], "title": ev["title"], "season": ev["season"],
                             "result": "W" if sign > 0 else ("OTL" if ot else "L"), "ovr": amt,
                             "morale": round(sign * 0.07 * swing, 3) if sign > 0 else round(-0.05 * swing, 3)}
    ev["status"] = "final"
    ev["result"] = {"home_goals": hg, "away_goals": ag, "overtime": ot, "winner_id": win_id}
    st = _state(s)
    st["history"] = (st.get("history") or [])[-40:] + [dict(ev)]
    w, l = teams.get(win_id), teams.get(lose_id)
    headline = f"{ev['title']}: {_abbr(w)} beat {_abbr(l)} {max(hg, ag)}-{min(hg, ag)}{' (OT)' if ot else ''}"
    note = (f"{ev['attendance']:,} fans at {ev['venue']}. {_tname(w)} carry the outdoor high (+morale, +1 OVR) "
            f"for the rest of the season; {_tname(l)} " + ("take a small morale hit after the OT loss." if ot else "nurse the hangover (-morale, -1 OVR)."))
    _wire(s, headline, note, win_id)
    _notify(s, headline, note)
    uid = _uid(s)
    mine = uid in (ev["home_id"], ev["away_id"])
    _popup(s, f"outdoor_final:{ev['key']}:{ev['season']}", {
        "kind": "showcase_game", "subkind": ev["key"], "title": ev["title"], "iso": ev["iso"],
        "home": ev["home"], "away": ev["away"], "home_goals": hg, "away_goals": ag, "overtime": ot,
        "venue": ev["venue"], "attendance": ev["attendance"], "outdoor": True,
        "morale_note": note, "user_involved": mine,
        "user_result": ("W" if win_id == uid else "L") if mine else None,
    })
    try:
        s.shown_event_keys.add(f"{ev['key']}_{ev['season']}")
    except Exception:
        pass


def _hype(s: Any, ev: Dict[str, Any]) -> None:
    key = f"outdoor_hype:{ev['key']}:{ev['season']}"
    shown = getattr(s, "shown_event_keys", set())
    if key in shown:
        return
    try:
        shown.add(key)
    except Exception:
        pass
    text = (f"{ev['away']['name']} at {ev['home']['name']} tomorrow under the open sky at {ev['venue']}. "
            f"{ev['capacity']:,} tickets sold" + (", and it's a rivalry game" if ev.get("rivalry") else "")
            + ". The winner rides it all season.")
    _wire(s, f"{ev['title']} hype builds", text, ev["home_id"])
    if ev["user_involved"]:
        _notify(s, f"{ev['title']} tomorrow", text)
        for t in (_teams(s).get(_uid(s)),):
            if t is not None:
                _bump_fans(t, 2)


# ------------------------------------------------------------------ jersey cycle
def _jersey_tick(s: Any, iso: str) -> None:
    if not iso or iso[5:7] != "07" or int(iso[8:10] or 0) < 20:
        return
    year = int(iso[:4])
    j = _state(s)["jersey"]
    if j.get("checked") == year:
        return
    j["checked"] = year
    rng = random.Random(hash((str(getattr(s, "session_id", "")), year, "jersey")) & 0x7FFFFFFF)
    if "next" not in j:
        j["next"] = year + rng.randint(1, 3)
        j["last"] = None
    if year < int(j["next"]):
        return
    j["last"] = year
    j["next"] = year + rng.randint(3, 5)
    _popup(s, f"jersey_release:{year}", {
        "kind": "jersey_release", "gm_alert": True, "theme": "info", "source_label": "Marketing",
        "headline": "It's jersey release year",
        "summary": ("The league's apparel partner is rolling out new sets. Marketing wants a fresh home and away "
                    "look for the unveil. Design it in Franchise Identity > Design Studio. A strong design lifts merch "
                    "and fan buzz, and a messy one gets roasted."),
        "how_to": [
            "Press \"Design the new set\" below. It opens Franchise Identity on the Design Studio tab.",
            "Under Jersey set, pick Home, then Away, and paint each one.",
            "Press \"Apply to the franchise\" to unveil the set.",
        ],
        "actions": [{"id": "open_design_studio", "label": "Design the new set", "primary": True, "slot": "home"}],
        "design_slot": "home",
    })


# ------------------------------------------------------------------ tick + payload
def tick(s: Any) -> None:
    iso = _today_iso(s)
    try:
        _jersey_tick(s, iso)
    except Exception:
        _log.debug("jersey tick failed", exc_info=True)
    # Announce in early October once the schedule is live.
    if not iso or iso[5:7] in ("07", "08"):
        return
    st = ensure_season(s)
    c = _cur(s)
    for ev in st.get("events") or []:
        if ev.get("status") != "scheduled":
            continue
        if ev["day"] - c == 1:
            _hype(s, ev)
        if c >= ev["day"]:
            g = _find_result(s, ev)
            if g is not None:
                _apply_result(s, ev, g)


def payload(s: Any) -> Dict[str, Any]:
    st = ensure_season(s)
    j = st.get("jersey") or {}
    return {
        "season": st.get("season"),
        "events": st.get("events") or [],
        "history": list(reversed(st.get("history") or []))[:12],
        "jersey_cycle": {"last": j.get("last"), "next": j.get("next")},
        "user_team_id": _uid(s),
    }
