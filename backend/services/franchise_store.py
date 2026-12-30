"""In-memory franchise sessions (MVP: single-process only)."""

from __future__ import annotations

import uuid
from typing import Dict, Optional

from services.franchise_session import FranchiseSession

# Changes every time the API process starts — lets the frontend drop stale session ids.
API_INSTANCE_ID: str = uuid.uuid4().hex

_SESSIONS: Dict[str, FranchiseSession] = {}

# Disk/code fingerprint currently served by /api/health. When it changes, old in-memory
# caches are obsolete (backend edits while uvicorn stayed up) and get rebuilt. The franchise stays.
_LIVE_CODE_REVISION: str = ""


def api_instance_id() -> str:
    return API_INSTANCE_ID


def live_code_revision() -> str:
    return _LIVE_CODE_REVISION


def set_live_code_revision(revision: Optional[str]) -> int:
    """
    Publish the current code fingerprint. Franchises in memory are carried over to
    the new revision with their derived payloads dropped. They used to be deleted here,
    which threw away an unsaved franchise whenever a file on disk changed.
    Returns number of sessions carried over.
    """
    global _LIVE_CODE_REVISION
    rev = str(revision or "").strip()
    if not rev:
        return 0
    if not _LIVE_CODE_REVISION:
        _LIVE_CODE_REVISION = rev
        return 0
    if rev == _LIVE_CODE_REVISION:
        return 0
    _LIVE_CODE_REVISION = rev
    for session in list(_SESSIONS.values()):
        _refresh_for_revision(session, rev)
    return len(_SESSIONS)


def _refresh_for_revision(session: FranchiseSession, rev: str) -> None:
    session.code_revision = rev
    for key in [k for k in vars(session) if k.startswith("_cached_") or k in ("_stats_central_json", "_trends_cache")]:
        setattr(session, key, None)


def active_session_count() -> int:
    return len(_SESSIONS)


def clear_all_sessions() -> int:
    count = len(_SESSIONS)
    _SESSIONS.clear()
    return count


def get_session(session_id: str) -> FranchiseSession | None:
    session = _SESSIONS.get(session_id)
    if session is None:
        # The server was restarted or updated: carry on from the player's autosave.
        from services import save_vault

        session = save_vault.revive(session_id)
        if session is None:
            return None
        _SESSIONS[session.session_id] = session
    stamped = str(getattr(session, "code_revision", "") or "").strip()
    live = _LIVE_CODE_REVISION
    if live and stamped != live:
        _refresh_for_revision(session, live)
    return session


def save_session(session: FranchiseSession) -> None:
    if _LIVE_CODE_REVISION and not str(getattr(session, "code_revision", "") or "").strip():
        session.code_revision = _LIVE_CODE_REVISION
    _SESSIONS[session.session_id] = session


def delete_session(session_id: str) -> None:
    _SESSIONS.pop(session_id, None)
