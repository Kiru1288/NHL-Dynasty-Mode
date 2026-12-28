"""A player sits on one club list at a time."""
from __future__ import annotations

from types import SimpleNamespace

from services.contract_economy import file_sent_down_players
from services.draft_rights_engine import move_prospect_to_ahl


def _team(**k):
    return SimpleNamespace(team_id="1", roster=[], ahl_roster=[], echl_roster=[], prospect_pool=[], **k)


def test_a_prospect_sent_to_the_ahl_leaves_the_nhl_list():
    t, p = _team(), SimpleNamespace(id="p1")
    t.roster = [p]
    move_prospect_to_ahl(SimpleNamespace(teams=[t]), p, t)
    assert t.roster == [] and t.ahl_roster == [p]


def test_old_saves_with_a_player_on_two_lists_are_repaired():
    t = _team()
    down = SimpleNamespace(id="a", in_minors=True, roster_location="ahl")
    up = SimpleNamespace(id="b", in_minors=False, roster_location="nhl")
    t.roster, t.ahl_roster = [down, up], [down, up]
    lg = SimpleNamespace(teams=[t])
    assert file_sent_down_players(lg) == 2
    assert t.roster == [up] and t.ahl_roster == [down]
    assert file_sent_down_players(lg) == 0


def test_an_older_player_promoted_to_the_nhl_signs_a_minimum_deal():
    from services.contract_economy import LEAGUE_MINIMUM_AAV_M, auto_sign_elc_on_promotion, has_active_contract

    t = _team()
    p = SimpleNamespace(id="p9", age=29, identity=SimpleNamespace(name="Late Bloomer", age=29), contract=None)
    t.roster = [p]
    res = auto_sign_elc_on_promotion(p, t, SimpleNamespace(teams=[t], free_agents=[]), 2027)
    assert res["ok"] and has_active_contract(p)
    assert abs(float(p.contract["cap_hit_m"]) - LEAGUE_MINIMUM_AAV_M) < 1e-6


def test_an_ahl_only_player_signs_an_nhl_deal_when_he_joins_the_club():
    from services.contract_economy import LEAGUE_MINIMUM_AAV_M, _recall_affiliate_player, uses_nhl_contract_slot

    t = _team()
    p = SimpleNamespace(id="p10", age=22, identity=SimpleNamespace(name="Farm Hand", age=22), signed_status="signed",
                        contract={"type": "AHL", "contract_type": "AHL", "is_nhl_spc": False, "nhl_spc": False,
                                  "standard_player_contract": False, "aav_m": 0.055, "cap_hit_m": 0.0,
                                  "years": 2, "years_remaining": 1, "expiry_year": 2029})
    t.roster, t.ahl_roster = [], [p]
    assert _recall_affiliate_player(t, p, SimpleNamespace(teams=[t], free_agents=[]), "ahl_roster")
    assert t.roster == [p] and t.ahl_roster == []
    assert uses_nhl_contract_slot(p) and abs(float(p.contract["cap_hit_m"]) - LEAGUE_MINIMUM_AAV_M) < 1e-6
