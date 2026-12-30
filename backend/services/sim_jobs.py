"""Background sim jobs.

A long sim used to be one HTTP request that stayed open for minutes. Any proxy hiccup in
that window became a 504 and the browser lost a result the server had finished. The sim now
runs in its own thread: the request that starts it returns at once, and the client asks for
the result with short calls it can safely repeat.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from typing import Any, Callable, Dict, Optional

_LOG = logging.getLogger(__name__)
_GUARD = threading.Lock()
WAIT_FOR_SLOT_SEC = 60.0
#: Latest job per franchise session. One is enough: a new sim supersedes the old answer.
_JOBS: Dict[str, Dict[str, Any]] = {}


def start(session_id: str, work: Callable[[], Any]) -> Optional[str]:
    """Run ``work`` in the background. None when this franchise already has a sim running."""
    from services.sim_guard import waiting_sim

    key = str(session_id or "")
    with _GUARD:
        cur = _JOBS.get(key)
        if cur and cur["status"] == "running":
            return None
        job = {"id": uuid.uuid4().hex, "status": "running", "started": time.time(), "result": None, "error": None, "code": 0}
        _JOBS[key] = job

    def _run() -> None:
        try:
            # A live-game call or a hub refresh may hold the slot for a moment. Wait for it: giving up at once
            # failed the whole sim with a 409 although nothing was wrong.
            with waiting_sim(key, WAIT_FOR_SLOT_SEC) as owned:
                if not owned:
                    job.update(code=409, error="A sim is already running for this franchise.", status="failed")
                    return
                job["result"] = work()
                job["status"] = "done"  # the GM gets the result; the league's paperwork follows
                _after(key)
        except Exception as exc:  # HTTPException carries its own status and detail
            code = int(getattr(exc, "status_code", 500) or 500)
            if code >= 500:
                _LOG.exception("background sim failed")
            job.update(code=code, error=getattr(exc, "detail", None) or str(exc) or "Sim failed", status="failed")
            with waiting_sim(key, WAIT_FOR_SLOT_SEC) as owned:
                if owned:
                    _after(key)

    threading.Thread(target=_run, name=f"sim-{key[:8]}", daemon=True).start()
    return str(job["id"])


def _after(session_id: str) -> None:
    from services import franchise_sim, save_vault

    if franchise_sim.run_pending_wrapup(session_id):
        save_vault.note_change(session_id)


def get(session_id: str, job_id: str) -> Optional[Dict[str, Any]]:
    job = _JOBS.get(str(session_id or ""))
    return job if job and job["id"] == str(job_id or "") else None


def running(session_id: str) -> Optional[str]:
    """Id of the sim still running for this franchise (a refreshed page picks it up again)."""
    job = _JOBS.get(str(session_id or ""))
    return str(job["id"]) if job and job["status"] == "running" else None
