"""Repairs that run once on an older save when it is opened.

Each step has a name that never changes. A save remembers the names it has had, so a step
runs once and a new game never needs the old ones. A step gets the live franchise and
changes it in place. If one fails the save is not opened and the file on disk stays as it was.

To mend old saves after a backend change: write a function, add it to the end of STEPS.
Steps never reset anything: they add what is missing or correct what is wrong.
"""

from __future__ import annotations

from typing import Any, Callable, List, Tuple


def _names_on_file(session: Any) -> None:
    """Saves from before the main menu do not know which franchise they belong to or who runs it."""
    if not str(getattr(session, "session_id", "") or ""):
        session.session_id = type(session).new_id()
    if not getattr(session, "gm_name", ""):
        session.gm_name = str(getattr(session, "head_coach_name", "") or "")


STEPS: List[Tuple[str, Callable[[Any], None]]] = [
    ("names-on-file", _names_on_file),
]


def run(session: Any) -> List[str]:
    had = list(getattr(session, "save_steps", None) or [])
    done: List[str] = []
    for name, step in STEPS:
        if name in had:
            continue
        step(session)
        had.append(name)
        done.append(name)
    session.save_steps = had
    return done


def stamp_new(session: Any) -> None:
    session.save_steps = [name for name, _ in STEPS]
