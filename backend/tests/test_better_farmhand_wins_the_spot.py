"""A 74 of 22 with decent potential used to block a 94 in the AHL all season."""
from types import SimpleNamespace

import pytest

from services import contract_economy as ce, cpu_roster_moves as cm


@pytest.fixture()
def by_attrs(monkeypatch):
    monkeypatch.setattr(ce, "_player_ovr", lambda p: p.ovr)
    monkeypatch.setattr(ce, "has_nmc", lambda p: p.nmc)
    monkeypatch.setattr(cm, "_age", lambda p: p.age)
    monkeypatch.setattr(cm, "_potential", lambda p: p.pot)


def man(ovr, age=22, pot=82, nmc=False):
    return SimpleNamespace(ovr=ovr, age=age, pot=pot, nmc=nmc)


def test_far_better_player_is_a_clear_upgrade(by_attrs):
    assert cm._clear_upgrade(man(94), man(74))


def test_close_calls_and_real_prospects_stay_protected(by_attrs):
    assert not cm._clear_upgrade(man(80), man(75))            # small gap
    assert not cm._clear_upgrade(man(84), man(74, pot=93))    # future star: do not risk him on waivers
    assert not cm._clear_upgrade(man(94), man(74, age=31, nmc=True))
