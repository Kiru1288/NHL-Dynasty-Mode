"""Today: urgent first, ideas capped, a broken desk never takes the page down."""
from types import SimpleNamespace as NS

from services import office_today as o


def test_order_cap_and_a_broken_desk(monkeypatch):
    def broken(s):
        raise RuntimeError("x")

    desks = [lambda s: [o._could(f"i{n}", "t", "x", "b", n) for n in range(6)], broken, lambda s: [o._must("late", "t", "x", "b", None), o._must("soon", "t", "x", "b", 2), o._must("now", "t", "x", "b", 0)]]
    for d in desks:
        d.__name__ = "desk"
    monkeypatch.setattr(o, "DESKS", desks)
    P = o.payload(NS())
    assert [r["tab"] for r in P["must"]] == ["now", "soon", "late"]
    assert [r["tab"] for r in P["could"]] == ["i5", "i4", "i3", "i2"] and P["more"] == 2


def test_every_desk_opens_a_real_tab():
    import inspect
    import re

    from services import gm_powers

    tabs = set(re.findall(r'_(?:must|could)\("(\w+)"', inspect.getsource(o)))
    known = inspect.getsource(gm_powers)
    assert len(tabs) >= 12 and all(f'"{t}": _tab_' in known for t in tabs)
