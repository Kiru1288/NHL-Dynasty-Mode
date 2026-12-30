"""A save must outlive changes to the game, and opening one must never harm it."""
from __future__ import annotations

import pickle
import random
import sys
import types
from types import SimpleNamespace

import pytest

from services import franchise_store, game_rules, save_updates, save_vault
from services.franchise_session import FranchiseSession


@pytest.fixture(autouse=True)
def _folder(tmp_path, monkeypatch):
    monkeypatch.setenv("NHL_SAVES_DIR", str(tmp_path))
    monkeypatch.delenv("NHL_HOSTED", raising=False)
    monkeypatch.setattr("services.franchise_command.apply", lambda s: None)
    monkeypatch.setattr(save_vault, "_no_save", {})
    monkeypatch.setattr(save_vault, "_dirty", {})
    yield
    franchise_store._SESSIONS.clear()


def _session(sid="abc"):
    s = FranchiseSession(session_id=sid, sim=random.Random(4), user_team_id="7", head_coach_name="Sam", coach_archetype="balanced")
    s.rules_number = game_rules.LATEST
    save_updates.stamp_new(s)
    return s


def _slots():
    return [m["slot"] for m in save_vault.listing()]


def test_round_trip_and_card():
    s = _session()
    s.timeline = ["won one"]
    out = save_vault.save(s, "My Run!")
    assert out["save"]["slot"] == "my-run" and out["saves"][0]["gm"] == "Sam"
    back, note = save_vault.open_save("my-run")
    assert back.timeline == ["won one"] and note == {}


def test_field_added_later_gets_its_starting_value():
    s = _session()
    del s.__dict__["box_score_records"], s.__dict__["trade_demands"]
    save_vault.save(s, "old")
    a, b = save_vault.open_save("old")[0], save_vault.open_save("old")[0]
    a.trade_demands["x"] = 1
    assert a.trade_demands == {"x": 1} and b.trade_demands == {}      # one each, not one shared
    assert "trade_demands" in pickle.loads(pickle.dumps(a)).__dict__


def _module(name, **things):
    m = types.ModuleType(name)
    m.__dict__.update(things)
    sys.modules[name] = m
    return m


def test_class_that_changed_moved_or_went(monkeypatch):
    src = "class Thing:\n    def __init__(self):\n        self.a = 1\n"
    old = _module("services._t_old")
    exec(src, old.__dict__)
    exec("class Dead:\n    pass\n", old.__dict__)
    s = _session()
    s.thing, s.dead = old.Thing(), old.Dead()
    save_vault.save(s, "t")
    new = _module("services._t_new", Moved=type("Moved", (), {}))
    monkeypatch.setattr(save_vault, "MOVED", {("services._t_old", "Thing"): ("services._t_new", "Moved")})
    del old.Dead
    back, _ = save_vault.open_save("t")
    assert type(back.thing) is new.Moved and back.thing.a == 1 and isinstance(back.dead, save_vault.Gone)
    del sys.modules["services._t_old"], sys.modules["services._t_new"]


def test_plain_class_takes_new_fields_from_its_init():
    class Plain:
        def __init__(self, x):
            self.x = x
            self.y = 3
            self.bag = []
            self.map = dict()

    save_vault._fit(Plain)
    p = Plain.__new__(Plain)
    assert p.y == 3 and p.bag == [] and p.map == {} and p.bag is p.bag
    with pytest.raises(AttributeError):
        p.x


def test_damaged_file_falls_back_to_the_copy_before():
    s = _session()
    save_vault.save(s, "x")
    s.timeline = ["later"]
    save_vault.save(s, "x")
    f = save_vault.folder() / "x.pkl"
    f.write_bytes(f.read_bytes()[:-40])
    back, note = save_vault.open_save("x")
    assert back.timeline == [] and note["earlier_copy"]
    assert save_vault.listing()[0]["earlier"]


def test_opening_never_changes_the_file():
    s = _session()
    s.save_steps = []
    s.__dict__.pop("rules_number")
    save_vault.save(s, "x")
    f = save_vault.folder() / "x.pkl"
    before = f.read_bytes()
    back, _ = save_vault.open_save("x")
    assert back.save_steps == [n for n, _ in save_updates.STEPS] and f.read_bytes() == before


def test_step_runs_once(monkeypatch):
    seen = []
    monkeypatch.setattr(save_updates, "STEPS", [("a", lambda s: seen.append("a"))])
    s = _session()
    s.save_steps = []
    save_updates.run(s)
    save_updates.run(s)
    assert seen == ["a"]


def test_old_save_keeps_its_rules_until_asked():
    s = _session()
    s.sim = None
    s.__dict__.pop("rules_number")
    save_vault.save(s, "x")
    kept = save_vault.open_save("x")[0]
    assert game_rules.number(kept) == 1 and game_rules.value(kept, "career_years") is False
    new = save_vault.open_save("x", rules="new")[0]
    assert game_rules.number(new) == game_rules.LATEST and game_rules.value(new, "career_years") is True
    assert save_vault.listing()[0]["new_rules"]


def test_engine_numbers_follow_the_save():
    s = SimpleNamespace(sim=SimpleNamespace(), rules_number=1)
    game_rules.apply(s)
    assert s.sim._GM_TOP_SHOT == 0
    game_rules.use_latest(s)
    from app.sim_engine.engine import SimEngine

    for k, v in game_rules._values(game_rules.LATEST).items():
        if k.startswith("engine."):
            assert getattr(s.sim, k[7:]) == v == getattr(SimEngine, k[7:])


def test_restart_carries_on_from_the_autosave():
    s = _session("live-one")
    s.timeline = ["day 40"]
    save_vault.autosave(s)
    franchise_store._SESSIONS.clear()
    assert franchise_store.get_session("live-one").timeline == ["day 40"]
    assert franchise_store.get_session("nobody") is None


def test_same_name_other_franchise_keeps_both():
    save_vault.save(_session("one"), "Run")
    save_vault.save(_session("two"), "Run")
    save_vault.save(_session("one"), "Run")
    assert sorted(_slots()) == ["run", "run-2"]


def test_delete_and_rename():
    save_vault.save(_session(), "Run")
    assert save_vault.rename("run", "Better")[0]["name"] == "Better"
    assert save_vault.remove("run") == [] and not list((save_vault.folder() / "_history" / "run").glob("*"))


def test_players_on_a_public_site_do_not_see_each_other(monkeypatch):
    monkeypatch.setenv("NHL_HOSTED", "1")
    save_vault.set_owner("ann")
    save_vault.save(_session("one"), "Run")
    save_vault.set_owner("bob")
    assert _slots() == []
    save_vault.set_owner("ann")
    assert _slots() == ["run"]
    save_vault.set_owner(None)
    assert _slots() == []


def test_file_may_not_run_programs():
    class Bad:
        def __reduce__(self):
            import os

            return (os.getcwd, ())

    with pytest.raises(pickle.UnpicklingError):
        save_vault._unpack(pickle.dumps(Bad()))


def test_autosave_waits_for_a_pause(monkeypatch):
    save_vault.note_change("a")
    d = save_vault._dirty["a"]
    now = d["since"]
    assert save_vault._due(now + 60) == []
    d["last"] = now + 200
    assert save_vault._due(now + 205) == [] and save_vault._due(now + 220) == ["a"]
