"""What the 3D player in the dossier needs: his club's real sweaters, number, letter, build and the ratings behind each move."""
from __future__ import annotations

import zlib
from typing import Any, Dict, List

_SKATER = [("skate", "Skate", ["skg_speed", "skg_acceleration", "skg_stride_efficiency"]),
           ("wrist", "Wrist shot", ["off_wrist_shot_accuracy", "off_wrist_shot_power"]),
           ("slap", "Slap shot", ["off_slap_shot_accuracy", "off_slap_shot_power"]),
           ("deke", "Deke", ["pc_deking", "pc_stickhandling"]),
           ("hit", "Body check", ["phy_checking", "phy_strength"])]
_GOALIE = [("ready", "Ready", ["g_positioning"]),
           ("butterfly", "Butterfly", ["g_reflexes", "g_rebound_control_g"]),
           ("glove", "Glove save", ["g_glove"]),
           ("blocker", "Blocker save", ["g_blocker"]),
           ("slide", "Push across", ["g_lateral_movement"])]
CELEBRATIONS = ["arms", "pump", "knees", "archer", "leap"]
NAMES = {"arms": "Arms up", "pump": "Fist pump", "knees": "Knee slide", "archer": "The archer", "leap": "Glass leap"}


def _val(ratings: Dict[str, Any], keys: List[str]) -> int:
    got = [float(ratings[k]) for k in keys if ratings.get(k) is not None]
    return int(round(sum(got) / len(got))) if got else 0


def figure(session: Any, player_id: Any, club: Any = None) -> Dict[str, Any]:
    from services import legacy_hall, player_search
    from services.sweater_numbers import shown_number

    entry = player_search.find_player_entry(session, str(player_id))
    if entry is None:
        return {"found": False}
    p, team = entry[0], next((x for x in entry[1:] if hasattr(x, "roster")), None) or club
    ident = getattr(p, "identity", None)
    raw = getattr(ident, "position", None) or getattr(p, "position", "")
    pos = str(getattr(raw, "value", raw) or "").upper().split(".")[-1]
    goalie = pos.startswith("G")
    shoots = getattr(ident, "shoots", None) or getattr(p, "shoots", "L")
    name = str(getattr(ident, "name", None) or getattr(p, "name", "") or "Player")
    out: Dict[str, Any] = {
        "found": True, "name": name, "pos": pos, "goalie": goalie, "number": shown_number(p),
        "hand": "R" if str(getattr(shoots, "value", shoots)).upper().split(".")[-1].startswith("R") else "L",
        "cm": float(getattr(ident, "height_cm", 0) or 185), "kg": float(getattr(ident, "weight_kg", 0) or 90),
        "letter": "", "club": None, "kits": {}, "moves": [],
    }
    if team is not None:
        tid = str(getattr(team, "team_id", None) or getattr(team, "id", "") or "")
        mark = str(getattr(p, "captaincy", "") or "").upper()
        out["letter"] = "C" if getattr(p, "is_captain", False) or mark in ("C", "CAPTAIN") else (
            "A" if getattr(p, "is_alternate", False) or mark in ("A", "ALTERNATE") else "")
        who = legacy_hall.current_identity(session, tid) or {}
        out["club"] = {"abbr": who.get("abbreviation"), "name": who.get("name"), "colors": who.get("colors"),
                       "crest": who.get("crest") if who.get("use_custom_crest") else None}
        out["kits"] = {k: v for k, v in (who.get("uniforms") or {}).items() if v}
    ratings = getattr(p, "ratings", None) or {}
    known = team is not None and bool(ratings)          # an undrafted player's ratings stay a scouting question
    for key, label, keys in _GOALIE if goalie else _SKATER:
        out["moves"].append({"key": key, "label": label, "rating": _val(ratings, keys) if known else None})
    own = CELEBRATIONS[zlib.crc32(str(player_id).encode()) % len(CELEBRATIONS)] if not goalie else "arms"
    out["moves"].append({"key": own, "label": "Celebrate", "rating": None, "note": NAMES[own]})
    rated = [m for m in out["moves"] if m["rating"]]
    out["best"] = max(rated, key=lambda m: m["rating"])["key"] if rated else out["moves"][0]["key"]
    return out


def moment(session: Any, kind: str, ids: List[str], years: int = 0, hit: float = 0.0) -> Dict[str, Any]:
    """The five-second 3D scene after a first-round pick, a big signing, a star traded in or the Cup. show False = not big enough."""
    from app.sim_engine.generation.player_headshots import merge_headshot_into_row
    from services import contract_economy as ce, player_search
    from services.lineup_integrity import user_team

    club = user_team(session)
    if club is None or kind not in ("draft", "sign", "trade", "captain", "cup", "award"):
        return {"show": False}
    city = str(getattr(club, "city", "") or getattr(club, "name", "") or "your club")

    def ovr(p: Any) -> int:
        v = float(p.ovr() if callable(getattr(p, "ovr", None)) else getattr(p, "ovr", 0) or 0)
        return int(round(v * 99 if v <= 1.5 else v))

    if kind == "cup":
        men = list(club.roster)
        man = next((p for p in men if getattr(p, "is_captain", False) or str(getattr(p, "captaincy", "") or "").upper() in ("C", "CAPTAIN")), None)
        if str(getattr(session, "champion_id", "") or (getattr(session, "playoff_live", None) or {}).get("champion_id") or "") != str(session.user_team_id):
            return {"show": False}
        man = man or max(men, key=ovr)
        title, line = "Stanley Cup champions", f"Lifts it first for {city}"
    else:
        men = [e[0] for e in (player_search.find_player_entry(session, i) for i in ids[:12]) if e]
        if not men:
            return {"show": False}
        man = max(men, key=ovr)
        if kind == "draft":
            title, line = f"Welcome to {city}", "First-round pick"
            for d in (getattr(session, "entry_draft", None) or {}).get("completed_picks") or []:
                if isinstance(d, dict) and str(d.get("prospect_id") or d.get("player_id") or "") == str(getattr(man, "id", "")):
                    n = int(d.get("overall_pick") or 0)
                    line = f"{n}{'th' if 10 < n % 100 < 14 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')} overall pick" if n else line
        elif kind == "award":
            if str(getattr(man, "id", "")) not in {str(p.id) for p in club.roster}:
                return {"show": False}
            title, line = "Award winner", f"Wins it for {city}"
        elif kind == "captain":
            title, line = "Your new captain", f"Wears the C for {city}"
        elif kind == "sign":
            years, hit = years or ce._contract_years_remaining(man), hit or ce._contract_cap_hit_m(man)
            if ovr(man) < 80 and hit < 5:
                return {"show": False}
            title, line = f"Signs with {city}", f"{years} year{'' if years == 1 else 's'}, ${round(hit, 2):g}M a year" if years and hit else "The deal is done"
        else:
            if ovr(man) < 80:
                return {"show": False}
            title, line = f"Welcome to {city}", "Traded in today"
    fig = figure(session, getattr(man, "id", ""), club)
    if not fig.get("found"):
        return {"show": False}
    if kind == "captain":
        fig["letter"] = "C"
    face = merge_headshot_into_row({"id": str(man.id), "player_id": str(man.id), "name": fig["name"], "position": fig["pos"],
                                    "age": int(getattr(man.identity, "age", 0) or 0), "nationality": str(getattr(man.identity, "nationality", "") or "")}, man)
    return {"show": True, "kind": kind, "title": title, "line": line, "player": face, "figure": fig,
            "move": "cup" if kind in ("cup", "award") else next(m["key"] for m in fig["moves"] if m["label"] == "Celebrate")}


def faces(session: Any) -> Dict[str, Any]:
    """Age, country and name by id, so a man nobody photographed gets the same drawn face on every screen."""
    from services import player_search as ps

    men: Dict[str, List[Any]] = {}

    def add(p: Any) -> None:
        who = getattr(p, "identity", None)
        nat = str(getattr(p, "nationality", "") or getattr(who, "nationality", "") or getattr(p, "birth_country", "") or getattr(who, "birth_country", "") or "")
        row = [ps._age(p), nat, ps._name(p)]
        photo = str(getattr(p, "nhl_headshot_url", "") or "")
        if photo:
            row.append(photo)
        for pid in {ps._pid(p), str(getattr(p, "id", "") or "")}:
            if pid:
                men[pid] = row

    for entry in ps.iter_all_players(session):
        add(entry[0])
    for p in list(getattr(session, "draft_class", None) or []):
        if not isinstance(p, dict):
            add(p)
    return {"men": men}
