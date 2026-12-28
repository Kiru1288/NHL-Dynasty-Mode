"""Send each big block of a response once.

The draft and offseason responses carry the same lists under several names (the draft goes
out as ``draft`` and again inside ``state``, the public board twice inside each), so one pick
was ~59 MB of JSON. ``compact`` keeps the first copy and lists the others in ``_aliases`` as
``[copy path, kept path]`` pairs; ``expandAliases`` in the frontend's api.js puts them back.
Only used when the client asks for it with ``X-Compact: 1``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

MIN_ITEMS = 8
MAX_DEPTH = 6

Path = Tuple[str, ...]


def _identity(value: Any) -> Any:
    """Same key only for blocks that are certain to serialize the same."""
    if isinstance(value, list):
        if len(value) >= MIN_ITEMS:
            if all(isinstance(x, dict) for x in value):
                # Copies of a list that hold the very same row objects.
                return ("rows", tuple(id(x) for x in value))
            return ("id", id(value))
    elif isinstance(value, dict) and len(value) >= MIN_ITEMS:
        return ("id", id(value))
    return None


def compact(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Copy of ``payload`` without repeated blocks. The input is not changed."""
    seen: Dict[Any, Path] = {}
    aliases: List[List[List[str]]] = []

    def walk(node: Dict[str, Any], path: Path) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for key, value in node.items():
            if isinstance(key, str) and isinstance(value, (list, dict)):
                here = path + (key,)
                ident = _identity(value)
                if ident is not None:
                    kept = seen.get(ident)
                    if kept is not None:
                        aliases.append([list(here), list(kept)])
                        continue
                    seen[ident] = here
                if isinstance(value, dict) and len(here) < MAX_DEPTH:
                    value = walk(value, here)
            out[key] = value
        return out

    out = walk(payload, ())
    if aliases:
        out["_aliases"] = aliases
    return out


def wants_compact(header: Any) -> bool:
    return isinstance(header, str) and header.strip() == "1"
