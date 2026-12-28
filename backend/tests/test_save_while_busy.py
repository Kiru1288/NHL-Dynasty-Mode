"""Saving or copying a franchise while a background job is still writing to it must wait, not crash."""
from __future__ import annotations

import copy
import pickle
import threading
import time

from services import franchise_command
from services.franchise_session import FranchiseSession


class _Late:
    """Pickles and copies fine, but slowly, so the writer gets its turn in between."""

    def __reduce__(self):
        time.sleep(0.002)
        return (_Late, ())


def _busy(target: dict, stop_after: float):
    end = time.time() + stop_after

    def run():
        i = 0
        while time.time() < end:
            target[f"new{i}"] = i
            i += 1
            time.sleep(0.001)

    t = threading.Thread(target=run)
    t.start()
    return t


def _session() -> FranchiseSession:
    s = FranchiseSession.__new__(FranchiseSession)
    s.session_id = "busy"
    s.user_team_id = "1"
    s.season_calendar_year = 2026
    s.notes = {i: _Late() for i in range(40)}
    return s


def test_copy_waits_for_a_background_job():
    s = _session()
    t = _busy(s.notes, 0.5)
    clone = copy.deepcopy(s)
    t.join()
    assert clone.notes is not s.notes and set(range(40)) <= set(clone.notes)


def test_save_waits_for_a_background_job(tmp_path, monkeypatch):
    monkeypatch.setattr(franchise_command, "save_dir", lambda: str(tmp_path))
    monkeypatch.setattr(franchise_command, "_meta_for", lambda session, name: {"name": name})
    monkeypatch.setattr(franchise_command, "list_saves", lambda: [])
    s = _session()
    t = _busy(s.notes, 0.5)
    out = franchise_command.save_to_disk(s, "busy")
    t.join()
    assert out["ok"]
    with open(tmp_path / f"{out['save']['slot']}.pkl", "rb") as fh:
        assert set(range(40)) <= set(pickle.load(fh).notes)
