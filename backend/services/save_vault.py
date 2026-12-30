"""Saves on disk: writing, listing, opening, autosaves and earlier copies.

One save is two files in the saves folder: ``<slot>.pkl`` (the franchise) and ``<slot>.json``
(the card the main menu shows). The last few versions of a slot are kept in ``_history``.

What makes a save outlive an update of the game:

* The file holds data only. Code always comes from the current version.
* A field the game added later is filled with its normal starting value (``_fit``).
* A class that moved is looked up in MOVED; one that is gone becomes an empty stand-in.
* ``save_updates`` mends stored data once, ``game_rules`` keeps the balance it began with.
* A file is never changed by opening it. If the newest copy is damaged, the one before opens.

On a public site set NHL_HOSTED=1: every browser then has its own folder, named after the
hash of the private id it sends (X-GM-Key), and only sees its own saves. NHL_SAVES_DIR moves
the folder off the code, so a deploy cannot touch it.
"""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import inspect
import io
import json
import logging
import os
import pickle
import re
import textwrap
import threading
import time
import zlib
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

_log = logging.getLogger(__name__)

MAGIC = b"NHLSAVE1"
KEEP = {"manual": 3, "auto": 2}
AUTO_AFTER = 180.0        # seconds of play between two autosaves
QUIET = 15.0              # and only once the player has let go for this long
AUTO_LATEST = 600.0       # but never later than this

_LOCK = threading.RLock()
_owner: ContextVar[str] = ContextVar("save_owner", default="")
_dirty: Dict[str, Dict[str, float]] = {}
_revive_lock = threading.Lock()
_no_save: Dict[str, float] = {}

#: (old module, old name) -> (new module, new name). Add a line when a saved class moves.
MOVED: Dict[Tuple[str, str], Tuple[str, str]] = {}


# --------------------------------------------------------------------------- folders
def hosted() -> bool:
    return os.environ.get("NHL_HOSTED", "") == "1"


def set_owner(key: Optional[str]) -> None:
    """Whose request this is. Only matters on a public site."""
    _owner.set(hashlib.sha256(str(key).encode()).hexdigest()[:32] if key else "")


def root() -> Path:
    base = os.environ.get("NHL_SAVES_DIR", "")
    return Path(base) if base else Path(__file__).resolve().parent.parent / "saves"


def folder() -> Path:
    d = root()
    if hosted():
        if not _owner.get():
            raise ValueError("This browser has no save folder yet. Reload the page.")
        d = d / "players" / _owner.get()
    d.mkdir(parents=True, exist_ok=True)
    return d


def slug(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_-]+", "-", str(name or "").strip()).strip("-").lower()
    return (s or "franchise")[:48]


# --------------------------------------------------------------------------- reading old data
class _Later:
    """Starting value of a field the save does not have. Made for one object the first time it is read."""

    def __init__(self, name: str, make: Callable[[], Any]) -> None:
        self.name, self.make = name, make

    def __get__(self, obj: Any, owner: Any = None) -> Any:
        if obj is None:
            raise AttributeError(self.name)
        value = self.make()
        obj.__dict__[self.name] = value
        return value


_EMPTY = {"list": list, "dict": dict, "set": set, "tuple": tuple}


def _starting_values(cls: type) -> Dict[str, Callable[[], Any]]:
    """Fields a new object of this class starts with, as far as they are plain values."""
    out: Dict[str, Callable[[], Any]] = {}
    if dataclasses.is_dataclass(cls):
        for f in dataclasses.fields(cls):
            if f.default_factory is not dataclasses.MISSING:
                out[f.name] = f.default_factory
    init = cls.__dict__.get("__init__")
    if init is None or dataclasses.is_dataclass(cls):
        return out
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(init)))
    except (OSError, TypeError, SyntaxError):
        return out
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            targets, val = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, val = [node.target], node.value
        else:
            continue
        for t in targets:
            if not (isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self"):
                continue
            if isinstance(val, ast.Call) and isinstance(val.func, ast.Name) and val.func.id in _EMPTY and not val.args and not val.keywords:
                out.setdefault(t.attr, _EMPTY[val.func.id])
                continue
            try:
                ast.literal_eval(val)
            except (ValueError, TypeError, SyntaxError):
                continue
            src = ast.unparse(val)
            out.setdefault(t.attr, lambda src=src: ast.literal_eval(src))
    return out


_fitted: Set[type] = set()


def _fit(cls: Any) -> None:
    if not isinstance(cls, type) or cls in _fitted:
        return
    _fitted.add(cls)
    if "__slots__" in cls.__dict__ or "__dict__" not in dir(cls):
        return
    for name, make in _starting_values(cls).items():
        if not hasattr(cls, name):
            try:
                setattr(cls, name, _Later(name, make))
            except (AttributeError, TypeError):
                pass


class Gone:
    """Stands in for something an old save mentions and the game no longer has."""

    def __init__(self, *a: Any, **k: Any) -> None:
        pass

    def __call__(self, *a: Any, **k: Any) -> None:
        return None


_PLAIN = {"collections", "datetime", "random", "copyreg", "decimal", "fractions", "uuid", "enum", "_codecs", "types", "functools", "pathlib", "array", "zoneinfo"}
_BUILTINS = {"set", "frozenset", "list", "dict", "tuple", "int", "float", "str", "bytes", "bytearray", "bool", "complex", "object", "slice", "range"}


class _Reader(pickle.Unpickler):
    missing: List[str]

    def find_class(self, module: str, name: str) -> Any:
        module, name = MOVED.get((module, name), (module, name))
        top = module.split(".")[0]
        if top in ("app", "services"):
            try:
                found = super().find_class(module, name)
            except (ImportError, AttributeError):
                self.missing.append(f"{module}.{name}")
                return Gone
            _fit(found)
            return found
        if top in _PLAIN or (module == "builtins" and name in _BUILTINS):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"A save may not contain {module}.{name}")


def _unpack(raw: bytes) -> Tuple[Any, List[str]]:
    if raw.startswith(MAGIC):
        n = int.from_bytes(raw[8:12], "big")
        head = json.loads(raw[12:12 + n])
        body = zlib.decompress(raw[12 + n:])
        if hashlib.sha256(body).hexdigest() != head.get("sum"):
            raise ValueError("The file is damaged.")
    else:
        body = raw                      # saves from before 29 Dec 2026
    rd = _Reader(io.BytesIO(body))
    rd.missing = []
    return rd.load(), rd.missing


# --------------------------------------------------------------------------- the card on the menu
_PHASES = {"preseason": "Preseason", "regular": "Regular season", "complete": "Season over", "playoff_ready": "Playoffs next",
           "playoffs": "Playoffs", "post_cup": "Cup won", "offseason": "Offseason"}


def card(session: Any, name: str, kind: str) -> Dict[str, Any]:
    from services import game_rules
    from services.franchise_command import _team_label, ensure_state

    tid = str(getattr(session, "user_team_id", "") or "")
    out: Dict[str, Any] = {
        "name": str(name or "Franchise")[:60], "kind": kind, "franchise": str(session.session_id),
        "team": _team_label(session), "team_id": tid, "gm": str(getattr(session, "head_coach_name", "") or ""),
        "season": getattr(session, "season_calendar_year", None), "phase": str(getattr(session, "phase", "") or ""),
        "saved_at": time.strftime("%Y-%m-%d %H:%M"), "stamp": time.time(), "rules": game_rules.number(session),
        "sliders_changed": sum(1 for v in (ensure_state(session).get("values") or {}).values() if v is not None),
    }
    out["phase_label"] = _PHASES.get(out["phase"], out["phase"].replace("_", " ").capitalize())
    try:
        i, cal = int(getattr(session, "calendar_cursor", 0) or 0), getattr(session, "nhl_calendar", None) or []
        if cal and out["phase"] in ("preseason", "regular", "playoffs"):
            out["date"] = str((cal[min(i, len(cal) - 1)] or {}).get("iso") or "")[:10]
        team = (getattr(session, "team_by_id", None) or {}).get(tid)
        out["abbr"] = str(getattr(team, "abbreviation", "") or getattr(team, "abbr", "") or "")
        rec = (getattr(getattr(session, "standings", None), "records", None) or {}).get(tid)
        if rec is not None:
            out["record"] = "-".join(str(int(getattr(rec, k, 0) or 0)) for k in ("wins", "losses", "otl"))
        years = getattr(session, "season_history", None) or []
        out["seasons"] = len(years)
        out["cups"] = sum(1 for y in years if isinstance(y, dict) and str(y.get("champion_id") or "") == tid)
        ch = getattr(session, "challenge", None)
        if isinstance(ch, dict):
            from services.challenges import spec

            out["challenge"] = str(spec(ch).get("title") or "")
    except Exception:
        _log.debug("save card incomplete", exc_info=True)
    return out


def _slots(d: Path) -> List[Dict[str, Any]]:
    out = []
    for f in d.glob("*.json"):
        pkl = f.with_suffix(".pkl")
        if f.name.startswith((".", "_")) or not pkl.exists():
            continue
        try:
            meta = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            meta = {"name": f.stem}
        st = pkl.stat()
        meta.update(slot=f.stem, bytes=st.st_size)
        meta.setdefault("kind", "manual")
        meta.setdefault("stamp", st.st_mtime)
        out.append(meta)
    out.sort(key=lambda m: float(m.get("stamp") or 0), reverse=True)
    return out


def listing() -> List[Dict[str, Any]]:
    from services import game_rules

    try:
        out = _slots(folder())
    except (OSError, ValueError):
        return []
    for m in out:
        m["new_rules"] = game_rules.waiting(m.get("rules") or 1)
        m["earlier"] = [{"id": p.stem, "stamp": p.stat().st_mtime} for p in _copies(m["slot"])]
    return out


# --------------------------------------------------------------------------- writing
def _copies(slot: str) -> List[Path]:
    d = folder() / "_history" / slot
    return sorted(d.glob("*.sav"), key=lambda p: p.stat().st_mtime, reverse=True) if d.exists() else []


def _keep_old(slot: str, pkl: Path, kind: str) -> None:
    """The version being replaced becomes an earlier copy."""
    if not pkl.exists():
        return
    d = folder() / "_history" / slot
    d.mkdir(parents=True, exist_ok=True)
    os.replace(pkl, d / f"{time.time_ns()}.sav")
    for old in _copies(slot)[KEEP.get(kind, 3):]:
        old.unlink(missing_ok=True)


def _freeze(session: Any) -> bytes:
    for attempt in range(10):           # a background job may still be filling a list
        try:
            return pickle.dumps(session, protocol=pickle.HIGHEST_PROTOCOL)
        except RuntimeError as exc:
            if "during iteration" not in str(exc) or attempt == 9:
                raise
            time.sleep(0.2 * (attempt + 1))
    raise RuntimeError("unreachable")


def _put(slot: str, body: bytes, meta: Dict[str, Any], kind: str) -> int:
    head = json.dumps({"sum": hashlib.sha256(body).hexdigest(), "format": 1}).encode()
    data = MAGIC + len(head).to_bytes(4, "big") + head + zlib.compress(body, 1)
    with _LOCK:
        d = folder()
        tmp = d / f".{slot}.tmp"
        with open(tmp, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        pkl = d / f"{slot}.pkl"
        _keep_old(slot, pkl, kind)
        os.replace(tmp, pkl)
        tj = d / f".{slot}.json.tmp"
        tj.write_text(json.dumps(meta), encoding="utf-8")
        os.replace(tj, d / f"{slot}.json")
    return len(data)


def _default_name(session: Any) -> str:
    from services.franchise_command import _team_label

    return f"{_team_label(session)} {getattr(session, 'season_calendar_year', '')}".strip()


def save(session: Any, name: str = "") -> Dict[str, Any]:
    name = str(name or "").strip() or _default_name(session)
    slot = slug(name)
    if slot.startswith("auto-"):
        slot = f"my-{slot}"[:48]
    meta = card(session, name, "manual")
    for old in _slots(folder()):
        # Same name, another franchise: keep both.
        if old["slot"] == slot and old.get("franchise") and old["franchise"] != meta["franchise"]:
            n = 2
            while (folder() / f"{slot[:44]}-{n}.pkl").exists():
                n += 1
            slot, meta["name"] = f"{slot[:44]}-{n}", f"{name[:55]} ({n})"
            break
    meta["slot"] = slot
    meta["bytes"] = _put(slot, _freeze(session), meta, "manual")
    note_saved(session.session_id)
    return {"ok": True, "save": meta, "saves": listing()}


def auto_slot(session_id: str) -> str:
    return f"auto-{slug(session_id)[:36]}"


def autosave(session: Any) -> Dict[str, Any]:
    slot = auto_slot(session.session_id)
    meta = card(session, _default_name(session), "auto")
    meta["slot"] = slot
    note_saved(session.session_id)      # first: a move made while this writes counts as new
    _put(slot, _freeze(session), meta, "auto")
    _no_save.pop(session.session_id, None)
    return meta


def remove(slot: str, franchise: str = "") -> List[Dict[str, Any]]:
    """Delete one save. With `franchise`, also close that franchise, or its next autosave would bring it back."""
    if franchise:
        from services.franchise_store import delete_session

        note_saved(franchise)
        delete_session(franchise)
    slot = slug(slot)
    with _LOCK:
        d = folder()
        for p in _copies(slot):
            p.unlink(missing_ok=True)
        (d / f"{slot}.pkl").unlink(missing_ok=True)
        (d / f"{slot}.json").unlink(missing_ok=True)
    return listing()


def rename(slot: str, name: str) -> List[Dict[str, Any]]:
    slot, name = slug(slot), str(name or "").strip()[:60]
    f = folder() / f"{slot}.json"
    if not name or not f.exists():
        raise ValueError("Type a name for the save.")
    with _LOCK:
        meta = json.loads(f.read_text(encoding="utf-8"))
        meta["name"] = name
        f.write_text(json.dumps(meta), encoding="utf-8")
    return listing()


# --------------------------------------------------------------------------- opening
def _ready(session: Any) -> Any:
    """Bring a franchise from disk up to this version of the game."""
    from services import game_rules, save_updates
    from services.franchise_command import apply as apply_sliders
    from services.franchise_store import live_code_revision

    save_updates.run(session)
    game_rules.apply(session)
    session.code_revision = live_code_revision() or str(getattr(session, "code_revision", "") or "")
    for key in [k for k in vars(session) if k.startswith("_cached_")]:
        setattr(session, key, None)
    session._draft_rankings_build_lock = threading.Lock()
    apply_sliders(session)
    return session


def open_save(slot: str, copy: str = "", rules: str = "keep") -> Tuple[Any, Dict[str, Any]]:
    """The franchise in a slot, or in one of its earlier copies. Falls back to an earlier copy when the file is damaged."""
    slot = slug(slot)
    pkl = folder() / f"{slot}.pkl"
    copies = _copies(slot)
    tries = [p for p in copies if p.stem == copy] if copy else [pkl, *copies]
    if not tries or (not pkl.exists() and not copies):
        raise ValueError("That save no longer exists.")
    note: Dict[str, Any] = {}
    problem: Optional[Exception] = None
    for p in tries:
        try:
            session, missing = _unpack(p.read_bytes())
            _ready(session)
            if rules == "new":
                from services import game_rules

                game_rules.use_latest(session)
            if missing:
                _log.warning("save %s mentions things the game no longer has: %s", slot, missing)
            if p != pkl and not copy:
                note["earlier_copy"] = time.strftime("%d %b, %H:%M", time.localtime(p.stat().st_mtime))
            return session, note
        except Exception as exc:
            _log.warning("could not open %s", p, exc_info=True)
            problem = problem or exc
    raise RuntimeError(f"This save could not be opened ({problem}). The file has not been changed.")


def revive(session_id: str) -> Any:
    """The server was restarted while somebody was playing: carry on from their autosave."""
    sid = str(session_id or "")
    if not sid or time.time() - _no_save.get(sid, 0) < 30:
        return None
    with _revive_lock:
        from services.franchise_store import _SESSIONS

        if sid in _SESSIONS:
            return _SESSIONS[sid]
        try:
            if (folder() / f"{auto_slot(sid)}.pkl").exists():
                session, _ = open_save(auto_slot(sid))
                if session.session_id == sid:
                    return session
        except Exception:
            _log.warning("autosave of %s could not be opened", sid, exc_info=True)
        _no_save[sid] = time.time()
    return None


# --------------------------------------------------------------------------- autosave clock
def note_change(session_id: Optional[str]) -> None:
    if session_id:
        now = time.time()
        d = _dirty.setdefault(session_id, {"since": now, "last": now, "owner": _owner.get()})
        d["last"] = now


def note_saved(session_id: str) -> None:
    _dirty.pop(session_id, None)


def _due(now: float) -> List[str]:
    return [sid for sid, d in list(_dirty.items())
            if now - d["since"] >= AUTO_AFTER and (now - d["last"] >= QUIET or now - d["since"] >= AUTO_LATEST)]


def autosave_now(session_id: str) -> Optional[Dict[str, Any]]:
    """Autosave unless a sim is running (it would catch the league halfway through a day)."""
    from services.franchise_store import _SESSIONS
    from services.sim_guard import waiting_sim

    session = _SESSIONS.get(session_id)
    if session is None:
        _dirty.pop(session_id, None)
        return None
    with waiting_sim(session_id, 1.0) as owned:
        return autosave(session) if owned else None


def _clock() -> None:
    while True:
        time.sleep(5)
        for sid in _due(time.time()):
            token = _owner.set(str((_dirty.get(sid) or {}).get("owner") or ""))
            try:
                autosave_now(sid)
            except Exception:
                _log.exception("autosave failed")
                d = _dirty.get(sid)
                if d:
                    d["since"] = time.time()
            finally:
                _owner.reset(token)


_started = False


def start_clock() -> None:
    global _started
    if not _started and os.environ.get("NHL_AUTOSAVE", "1") != "0":
        _started = True
        threading.Thread(target=_clock, name="autosave", daemon=True).start()
