"""Background screen builds step aside while the player's own action is running.

After every sim or offseason step the server pre-builds the Rosters and Trade Hub payloads
on a thread. Python runs one thread at a time, so when the next click arrived mid-build the
two shared the CPU and the click took about twice as long, for a build that click was about
to throw away. The API marks each franchise action here; background builds wait for a quiet
moment and drop out as soon as an action starts.
"""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from functools import wraps
from typing import Any, Callable, Iterator, TypeVar

_F = TypeVar("_F", bound=Callable[..., Any])

_LOCK = threading.Lock()
_active = 0
_last_end = 0.0
_local = threading.local()


class BackgroundYield(BaseException):
    """Raised inside a background build. Not an ``Exception`` so per-row guards let it through."""


@contextmanager
def action() -> Iterator[None]:
    """Wrap a player action (any request that can change the franchise)."""
    global _active, _last_end
    with _LOCK:
        _active += 1
    try:
        yield
    finally:
        with _LOCK:
            _active -= 1
            _last_end = time.monotonic()


def busy() -> bool:
    return _active > 0


def idle_for(seconds: float) -> bool:
    """True when no action is running and none ended within ``seconds``."""
    return _active == 0 and time.monotonic() - _last_end >= seconds


@contextmanager
def background() -> Iterator[None]:
    """Mark this thread as a background build, so ``checkpoint`` may stop it."""
    _local.on = True
    try:
        yield
    finally:
        _local.on = False


def in_background() -> bool:
    return bool(getattr(_local, "on", False))


# The farm leagues, drama and the draft class catch up to the calendar from more than one
# place (a sim, a page that needs today's numbers). Two at once signed the same free agent
# for two ECHL clubs, so only one thread at a time may move them.
_CATCH_UP = threading.RLock()


def one_at_a_time(fn: _F) -> _F:
    @wraps(fn)
    def run(*args, **kwargs):
        with _CATCH_UP:
            return fn(*args, **kwargs)

    return run  # type: ignore[return-value]


def checkpoint() -> None:
    """Call between items of a long build. Does nothing outside a background build."""
    if _active and getattr(_local, "on", False):
        raise BackgroundYield()
