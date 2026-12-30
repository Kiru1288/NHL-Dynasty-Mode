"""The story of a career: what a player will be remembered for, in the Legacy Hall."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

SHAPES = {  # title, one line
    "rise_fall": ("Rose, then fell", "He had it all for a while."),
    "back": ("Fell, then got back up", "The bad chapter was not the last one."),
    "climb": ("Kept climbing", "Every time it mattered, he got better."),
    "slide": ("One blow after another", "Life never quite let him be the player he could have been."),
    "made": ("The making of him", "One story changed his career for the better."),
    "broke": ("The one that broke him", "He was never the same player afterwards."),
    "steady": ("A life well lived", "Plenty happened. He took it as it came."),
}


def _shape(ch: List[Dict[str, Any]]) -> str:
    big = [c["grade"] for c in ch if c["grade"] in (1, 4)]
    if not big:
        return "steady"
    ups, downs = big.count(4), big.count(1)
    if ups and downs:
        return "back" if big[-1] == 4 else "rise_fall"
    if ups:
        return "climb" if ups > 1 else "made"
    return "slide" if downs > 1 else "broke"


def _facts(session: Any, lg: Dict[str, Any], pid: str) -> List[str]:
    """Only things his record really shows."""
    from services.legacy_hall import _i
    pr = lg["players"].get(pid) or {}
    out = []
    cups = len(pr.get("championships") or [])
    if cups:
        out.append(f"Won the Cup{'' if cups == 1 else f' {cups} times'}")
    wins = [a for a in pr.get("awards") or [] if str(a.get("place")) in ("None", "1")]
    if wins:
        out.append(f"{len(wins)} award{'' if len(wins) == 1 else 's'}")
    clubs = {s.get("team_id") for s in pr.get("seasons") or [] if s.get("team_id") and not s.get("aggregate")}
    years = {s.get("season") for s in pr.get("seasons") or [] if s.get("season")}
    if len(clubs) >= 4:
        out.append(f"Played for {len(clubs)} clubs")
    elif len(clubs) == 1 and len(years) >= 6:
        out.append("One club all the way")
    pick = _i((pr.get("draft") or {}).get("overall") or (pr.get("draft") or {}).get("pick"))
    if pick:
        out.append(f"Drafted {pick}{'th' if 10 <= pick % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(pick % 10, 'th')}")
    if pid in lg["hof"]:
        out.append("Hall of Fame")
    return out


def career(session: Any, pid: str, lg: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    from services.legacy_hall import ensure_legacy
    lg = lg or ensure_legacy(session)
    rec = (lg.get("life_stories") or {}).get(str(pid))
    if not rec or not rec.get("chapters"):
        return None
    ch = rec["chapters"]
    shape = _shape(ch)
    best = max(ch, key=lambda c: (c["grade"] in (1, 4), abs(c["to"] - c["from"]), c["season"]))
    title, line = SHAPES[shape]
    from services.life_wants import faces
    who = faces(session, [{"player_id": str(pid)}])[0]
    return {**who, **{k: rec.get(k) for k in ("player_id", "name", "pos", "team", "team_id", "peak")}, "overall": rec.get("ovr"), "shape": shape,
            "title": title, "line": line, "defining": best, "chapters": list(reversed(ch)), "facts": _facts(session, lg, str(pid)),
            "net": sum(c["to"] - c["from"] for c in ch)}


def careers(session: Any, tid: str) -> Dict[str, Any]:
    from services.legacy_hall import ensure_legacy
    lg = ensure_legacy(session)
    rows = [career(session, pid, lg) for pid in (lg.get("life_stories") or {})]
    rows = [r for r in rows if r]
    for r in rows:
        r["ours"] = any(c["team_id"] == tid for c in r["chapters"])
    rows.sort(key=lambda r: (r["defining"]["grade"] in (1, 4), len(r["chapters"]), r["peak"] or 0), reverse=True)
    from services.life_wants import faces
    ours, rest = [r for r in rows if r["ours"]], [r for r in rows if not r["ours"]]
    return {"ours": faces(session, ours[:60]), "league": faces(session, rest[:60]), "total": len(rows)}
