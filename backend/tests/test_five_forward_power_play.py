"""Five forwards on the top power play concede more shorthanded goals; four and a D do not."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "SimEngine") not in sys.path:
    sys.path.insert(0, str(ROOT / "SimEngine"))

from app.sim_engine.engine import SimEngine  # noqa: E402


def _profile(points):
    slots = dict(zip(("LW", "C", "RW", "LD", "RD"), ("f1", "f2", "f3", *points)))
    roster = [SimpleNamespace(id=f"f{i}", position="C") for i in range(1, 6)]
    roster += [SimpleNamespace(id=f"d{i}", position="D") for i in range(1, 3)]
    team = SimpleNamespace(roster=roster, _franchise_saved_pp=[{"id": "pp1", "slots": slots}])
    engine = SimEngine.__new__(SimEngine)
    assert len(engine._gm_st_unit(team, "_franchise_saved_pp", "pp1", list(slots))) == 5
    return engine._gm_special_teams_profile(team)


@pytest.mark.parametrize("points,expected", [(("f4", "f5"), 1.25), (("f4", "d1"), 1.0), (("d1", "d2"), 1.0)])
def test_only_five_forwards_raise_shorthanded_risk(points, expected):
    assert _profile(points)["sh_against"] == pytest.approx(expected)
