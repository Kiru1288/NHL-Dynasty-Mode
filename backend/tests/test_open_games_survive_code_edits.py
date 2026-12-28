"""Editing a file while the server runs must not delete the franchises people have open."""
from types import SimpleNamespace

from services import franchise_store as store


def test_code_change_keeps_open_sessions(monkeypatch):
    monkeypatch.setattr(store, "_SESSIONS", {})
    monkeypatch.setattr(store, "_LIVE_CODE_REVISION", "")
    store.set_live_code_revision("first")
    store.save_session(SimpleNamespace(session_id="mine", code_revision=""))
    store.set_live_code_revision("edited on disk")
    assert store.get_session("mine") is not None
    store.save_session(SimpleNamespace(session_id="later", code_revision=store.live_code_revision()))
    assert store.get_session("later") is not None


def test_finished_world_juniors_is_kept():
    from services.wjc_tournament import archive_payload, archived_tournament, history_payload

    session = SimpleNamespace(season_calendar_year=2027, wjc_history=[])
    archive_payload(session, {"standings": [{"code": "CAN"}], "all_games": [{"home": "CAN"}], "camp_cuts": {"x": 1}})
    session.season_calendar_year = 2028  # the new season drops the live bundle
    kept = archived_tournament(session, 2028)
    assert kept["standings"][0]["code"] == "CAN" and kept["medals_final"] and "camp_cuts" not in kept
    assert history_payload(session)["saved_years"] == [2028]
    assert archived_tournament(session, 2031) is None
