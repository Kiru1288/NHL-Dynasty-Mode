"""Goal tapes: every goal your club scores while you watch is kept, picture and all, to replay from any side years later.

The browser cuts the tape (it has the exact frames it just showed) and sends it here. A tape is about 9 seconds of
positions, zipped to a few kilobytes. The newest ``ROLL`` stay; a starred one stays for good, up to ``STARS``.

State: ``session.goal_tapes`` = {"n", "rows": [{... what it was ..., "star", "z": bytes}]}, newest first.
"""
from __future__ import annotations

import json
import math
import zlib
from typing import Any, Dict, List

ROLL, STARS = 40, 40
MAX_BYTES = 400_000
TEXT = ("scorer", "scorer_id", "goalie", "how", "strength", "clock", "home", "away")
WHOLE = ("period", "home_score", "away_score")


def _state(s: Any) -> Dict[str, Any]:
    st = getattr(s, "goal_tapes", None)
    if not isinstance(st, dict):
        st = s.goal_tapes = {"n": 0, "rows": []}
    return st


def _iso(s: Any) -> str:
    from datetime import timedelta

    d0 = getattr(s, "season_start_date", None)
    try:
        return (d0 + timedelta(days=int(getattr(s, "calendar_cursor", 0) or 0))).isoformat()[:10]
    except Exception:
        try:
            from services.coaching_staff import _iso as day

            return str(day(s))[:10]
        except Exception:
            return ""


def _frames(raw: Any) -> List[Dict[str, Any]]:
    if not isinstance(raw, list) or not 20 <= len(raw) <= 160:
        raise ValueError("That tape is too short or too long.")
    num = lambda v: round(float(v), 2) if math.isfinite(float(v)) else 0.0  # noqa: E731
    out = []
    for f in raw:
        out.append({"t": num(f["t"]), "p": [[str(r[0]), *(num(v) for v in r[1:5])] for r in f["p"][:14]], "pk": [num(f["pk"][0]), num(f["pk"][1])], "pz": num(f.get("pz") or 0), "c": str(f["c"]) if f.get("c") is not None else None})
    return out


def add(s: Any, body: Dict[str, Any]) -> Dict[str, Any]:
    st = _state(s)
    meta, extra = body.get("meta") or {}, {k: body.get(k) for k in ("roster", "colors", "teams")}
    try:
        clip = {"frames": _frames(body.get("frames")), "key": int(body.get("key") or 0), "spot": [round(float(v), 1) for v in body["spot"][:2]], "mark": str(body.get("mark") or "")}
    except (KeyError, TypeError, IndexError):
        raise ValueError("That tape is damaged.")
    clip["key"] = max(0, min(len(clip["frames"]) - 1, clip["key"]))
    raw = json.dumps({**extra, "clip": clip}, separators=(",", ":")).encode()
    if len(raw) > MAX_BYTES:
        raise ValueError("That tape is too big.")
    row = {**{k: str(meta.get(k) or "")[:60] for k in TEXT}, **{k: int(meta.get(k) or 0) for k in WHOLE}, "assists": [str(a)[:60] for a in (meta.get("assists") or [])[:2]],
           "season": int(getattr(s, "season_calendar_year", 0) or 0), "iso": _iso(s), "playoffs": str(getattr(s, "phase", "")) == "playoffs"}
    if any(all(r[k] == row[k] for k in ("season", "iso", "home", "away", "period", "clock", "scorer_id")) for r in st["rows"]):
        return {"ok": True}                                    # he reloaded the page and saw it again
    st["n"] += 1
    st["rows"].insert(0, {"id": st["n"], "star": False, **row, "z": zlib.compress(raw, 9)})
    loose = [r for r in st["rows"] if not r["star"]]
    for r in loose[ROLL:]:
        st["rows"].remove(r)
    return {"ok": True}


def payload(s: Any) -> Dict[str, Any]:
    rows = _state(s)["rows"]
    return {"roll": ROLL, "stars": sum(r["star"] for r in rows), "rows": [{k: v for k, v in r.items() if k != "z"} for r in rows]}


def act(s: Any, body: Dict[str, Any]) -> Dict[str, Any]:
    do, st = str(body.get("do") or ""), _state(s)
    if do == "tape":
        return add(s, body)
    r = next((r for r in st["rows"] if r["id"] == int(body.get("id") or 0)), None)
    if r is None:
        raise ValueError("That tape is gone.")
    if do == "load":
        return {"ok": True, "id": r["id"], **json.loads(zlib.decompress(r["z"]))}
    if do == "star":
        if not r["star"] and sum(x["star"] for x in st["rows"]) >= STARS:
            raise ValueError(f"You can keep {STARS} tapes for good. Take the star off another one first.")
        r["star"] = not r["star"]
        return {"ok": True, "message": "Kept for good." if r["star"] else "It goes when newer goals need the room."}
    if do == "drop":
        st["rows"].remove(r)
        return {"ok": True, "message": "Tape thrown away."}
    raise ValueError("Unknown action.")
