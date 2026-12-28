"""Farm deals: the staff renews them on July 1, the GM can step in; AHL growth choices matter."""
from types import SimpleNamespace as NS
from unittest.mock import patch

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "SimEngine"))

from services import ahl_league as al
from services import contract_economy as ce
from services import farm_desk as fd


def _player(pid, age, ovr, pot, years=1, kind="AHL", pos="C"):
    return NS(
        id=pid, player_id=pid, name=pid, age=age, ovr=ovr / 99.0, potential=pot, retired=False,
        identity=NS(name=pid, age=age, position=pos), pending_july1_expiry=years == 1,
        contract={"type": kind, "contract_type": kind, "years_remaining": years, "aav_m": 0.055, "rights_status": kind,
                  "expiry_year": 2027 + years, "pending_july1_expiry": years == 1},
        ratings={"ovr": ovr, "dev_potential": pot},
    )


@pytest.fixture
def club():
    team = NS(team_id="OTT", id="OTT", roster=[], ahl_roster=[_player("vet", 28, 62, 63), _player("kid", 21, 66, 74), _player("out", 27, 60, 61)],
              echl_roster=[_player("east", 25, 55, 56, kind="ECHL")], prospect_pool=[], rfa_rights=[])
    league = NS(teams=[team], free_agents=[], players=[])
    return NS(user_team_id="OTT", team_by_id={"OTT": team}, sim=NS(league=league), season_calendar_year=2027, notifications=[], calendar_cursor=0), team, league


def test_staff_renews_everyone_the_gm_left_alone(club):
    session, team, league = club
    fd.farm_deal(session, "out", "let_go")
    ce.expire_pending_july1_contracts(session)
    assert {p.id for p in team.ahl_roster + team.echl_roster} == {"vet", "kid", "east"}
    assert [p.id for p in league.free_agents] == ["out"]
    # Dated for next season, so opening free agency doesn't drop him as unsigned.
    vet = next(p for p in team.ahl_roster if p.id == "vet")
    assert vet.contract["expiry_year"] == 2029 and vet.contract["years_remaining"] == 1
    assert not ce._walks_without_new_deal(vet, 2027)
    assert fd.auto_sign_farm(session) == []


def test_gm_can_pick_the_deal(club):
    session, team, _ = club
    assert "2 years" in fd.farm_deal(session, "vet", "ahl", 2)
    assert next(p for p in team.ahl_roster if p.id == "vet").contract["years_remaining"] == 2
    with pytest.raises(ValueError):
        fd.farm_deal(session, "vet", "ahl", 1)
    rows = {r["player_id"]: r for r in fd.farm_payload(session)["players"]}
    assert rows["vet"]["status"] == "signed" and rows["east"]["plan_kind"] == "echl"


def test_farm_deals_wait_for_july_even_for_young_players(club):
    _, team, league = club
    kid = next(p for p in team.ahl_roster if p.id == "kid")
    assert ce.handle_player_contract_expiry(kid, team, league, 2027, defer_july1_ufa=True) == "kept"


def test_mentor_and_plan_change_growth(club):
    session, team, _ = club
    lead = {"vet": 90, "kid": 50, "out": 30}
    with patch.object(al, "_leadership", side_effect=lambda p: lead.get(p.id, 50)):
        def growth():
            al.refresh_ahl_development(session)
            return session._ahl_growth_index["kid"]

        base = growth()
        al._dev_plan(session)["mentors"] = {"kid": "vet"}
        good = growth()
        al._dev_plan(session)["mentors"] = {"kid": "out"}
        assert growth() < base < good
        al._dev_plan(session)["mentors"] = {}
        al._dev_plan(session)["style"] = "kids"
        assert growth() > base and al._room_edge(session, team) < 0.5
        with pytest.raises(ValueError):
            al.set_ahl_development(session, {"kid_id": "vet", "mentor_id": "kid"})
