"""Stars get a bigger share of their team's goals; everybody up to an 86 is left alone."""
import types

from app.sim_engine.engine import SimEngine


def _w(monkeypatch, ovr, defense=False):
    e = SimEngine.__new__(SimEngine)
    monkeypatch.setattr(SimEngine, "_gm_ovr_0_100", lambda self, p: p.ovr)
    monkeypatch.setattr(SimEngine, "_gm_is_defense", lambda self, p: p.d)
    return e._gm_top_end(types.SimpleNamespace(ovr=ovr, d=defense))


def test_top_end_curve(monkeypatch):
    assert _w(monkeypatch, 74) == _w(monkeypatch, 86) == 0
    assert 0 < _w(monkeypatch, 90) < _w(monkeypatch, 96) < _w(monkeypatch, 99) <= 1.3
    assert _w(monkeypatch, 96, True) < 0.5 * _w(monkeypatch, 96)


def test_the_lift_is_real_but_small():
    assert 0.05 <= SimEngine._GM_TOP_SHOT <= 0.30 and 0.05 <= SimEngine._GM_TOP_FINISH <= 0.25 and 0.1 <= SimEngine._GM_TOP_LINE <= 0.35
