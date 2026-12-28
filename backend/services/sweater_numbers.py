"""Sweater numbers: every player on a club gets one, keeps it, and never wears a retired one.

The number is stored on the player (``jersey_number``), so it is saved with the franchise. Players who already
have a number keep it; only a clash inside the same club or a retired number moves somebody.
"""
from __future__ import annotations

import zlib
from typing import Any, Iterable, List, Optional, Set

_POOL = {
    "G": [1, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 50, 60, 70, 72],
    "D": [2, 3, 4, 5, 6, 7, 8, 22, 24, 25, 26, 27, 28, 29, 33, 41, 43, 44, 45, 46, 47, 48, 51, 52, 53, 54, 55, 56, 57, 58, 59, 61, 62, 63, 65, 72, 74, 76, 77, 83],
    "F": [8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 34, 36, 37, 38, 39, 40, 42, 43, 45, 46, 48, 49, 57, 61, 62,
          63, 64, 67, 71, 73, 78, 79, 81, 82, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98],
}


def _valid(v: Any) -> Optional[int]:
    try:
        n = int(v)
    except (TypeError, ValueError):
        return None
    return n if 1 <= n <= 98 else None


def shown_number(p: Any) -> Optional[int]:
    """The number on his back. A real player's own number (``sweater_number``, from the NHL roster) comes first;
    ``jersey_number`` only wins when it was given because his own was taken on this club (``_jersey_moved``)."""
    mine, given = _valid(getattr(p, "sweater_number", None)), _valid(getattr(p, "jersey_number", None))
    return given if mine is None or (given is not None and getattr(p, "_jersey_moved", False)) else mine


def _num(p: Any) -> Optional[int]:
    return shown_number(p)


def _group(p: Any) -> str:
    pos = getattr(getattr(p, "identity", None), "position", None) or getattr(p, "position", None)
    raw = str(getattr(pos, "value", pos) or "").upper().split(".")[-1]
    return "G" if raw.startswith("G") else ("D" if raw in ("D", "LD", "RD", "DEF", "DEFENSE") else "F")


def retired_numbers(session: Any, team: Any) -> Set[int]:
    out: Set[int] = {99}
    tid = str(getattr(team, "team_id", None) or getattr(team, "id", "") or "")
    book: Iterable[Any] = list(((getattr(session, "legacy", None) or {}).get("retired_numbers", {}) or {}).get(tid, {}) or [])
    for v in list(book) + list(getattr(team, "retired_numbers", None) or []):
        v = v.get("number") if isinstance(v, dict) else v
        try:
            out.add(int(v))
        except (TypeError, ValueError):
            continue
    return out


def ensure_team_numbers(session: Any, team: Any) -> int:
    """Give a number to every player of the club who has none (or shares one). Returns how many were assigned."""
    players: List[Any] = [p for p in (getattr(team, "roster", None) or getattr(team, "players", None) or []) if p is not None]
    used = retired_numbers(session, team)
    todo = []
    # On a clash the man with a number of his own keeps it: made-up numbers move first.
    for p in sorted(players, key=lambda q: (_valid(getattr(q, "sweater_number", None)) is None, bool(getattr(q, "_jersey_moved", False)))):
        n = _num(p)
        if n is None or n in used:
            todo.append(p)
        else:
            used.add(n)
    todo.sort(key=lambda p: str(getattr(p, "id", "")))
    for p in todo:
        pool = _POOL[_group(p)]
        start = zlib.crc32(str(getattr(p, "id", "")).encode()) % len(pool)
        order = pool[start:] + pool[:start] + [n for n in range(2, 99) if n not in pool]
        n = next((x for x in order if x not in used), None)
        if n is None:
            break
        used.add(n)
        try:
            p.jersey_number = n
            p._jersey_moved = True
        except Exception:
            continue
    return len(todo)


def tick(session: Any) -> int:
    """Every club whose roster changed since the last look: new men get a number, two men never share one."""
    seen = session.__dict__.setdefault("_sweater_seen", {})
    n = 0
    for tid, team in dict(getattr(session, "team_by_id", None) or {}).items():
        sig = hash(frozenset(str(getattr(p, "id", "")) for p in getattr(team, "roster", None) or []))
        if seen.get(str(tid)) != sig:
            ensure_team_numbers(session, team)
            seen[str(tid)] = sig
            n += 1
    return n
