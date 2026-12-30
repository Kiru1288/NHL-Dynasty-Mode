"""Which balance numbers a franchise plays with.

A franchise keeps the rules it started with. A later update to the game's balance is a new
entry at the end of RULES: franchises started after it use it, older ones carry on as they
were until the player picks "Use the new rules" on the main menu.

To change the balance later: add an entry with the next number, the numbers that changed
and one plain sentence for the player. Never edit an entry that has shipped.

A bug fix is not a rule. Fix the code and every save gets it; if stored data needs mending
too, add a step to services/save_updates.py.
"""

from __future__ import annotations

from typing import Any, Dict, List

RULES: List[Dict[str, Any]] = [
    {
        "n": 1, "date": "2026-11-01", "title": "First rules", "notes": [],
        # engine.* is set on the save's own sim engine; the rest is read with value().
        "values": {"engine._GM_TOP_SHOT": 0.0, "engine._GM_TOP_FINISH": 0.0, "engine._GM_TOP_ASSIST": 0.0,
                   "engine._GM_TOP_LINE": 0.0, "career_years": False},
    },
    {
        "n": 2, "date": "2026-12-28", "title": "Star scoring and career years",
        "notes": ["Stars score more and get a bigger share of their team's goals.",
                  "Depth players can have a career year in the right spot or a contract year."],
        "values": {"engine._GM_TOP_SHOT": 0.15, "engine._GM_TOP_FINISH": 0.09, "engine._GM_TOP_ASSIST": 1.0,
                   "engine._GM_TOP_LINE": 0.22, "career_years": True},
    },
]
LATEST = RULES[-1]["n"]


def number(session: Any) -> int:
    """A save from before rules were tracked plays by the first set."""
    return int(getattr(session, "rules_number", 0) or 1)


def _values(n: int) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for r in RULES:
        if r["n"] <= n:
            out.update(r["values"])
    return out


def value(session: Any, key: str, default: Any = None) -> Any:
    return _values(number(session)).get(key, default)


def apply(session: Any) -> None:
    sim = getattr(session, "sim", None)
    for key, v in _values(number(session)).items():
        if key.startswith("engine.") and sim is not None:
            setattr(sim, key[7:], v)


def stamp_new(session: Any) -> None:
    session.rules_number = LATEST
    apply(session)


def use_latest(session: Any) -> None:
    session.rules_number = LATEST
    apply(session)


def waiting(n: int) -> List[Dict[str, Any]]:
    """What a save on rules `n` has not taken yet."""
    return [{"n": r["n"], "date": r["date"], "title": r["title"], "notes": r["notes"]} for r in RULES if r["n"] > int(n or 1)]
