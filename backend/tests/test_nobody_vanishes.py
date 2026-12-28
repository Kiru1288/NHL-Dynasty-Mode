"""Players must always be somewhere: a club, the market or retirement."""
import sys
from pathlib import Path
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT.parent, ROOT.parent / "SimEngine", ROOT.parent / "SimEngine" / "app"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from services import contract_economy as ce, franchise_offseason as fo  # noqa: E402


def _prospect(pid, years):
    return NS(id=pid, rights_expiry_year=2026, retired=False, signed_status="signed" if years else "unsigned",
              contract={"years_remaining": years} if years else None, nhl_rights_team_id="1", rights_team_id="1", drafted_by="1")


def test_signed_prospect_keeps_his_club_when_draft_rights_lapse():
    signed, unsigned = _prospect("a", 2), _prospect("b", 0)
    team = NS(prospect_pool=[signed, unsigned])
    league = NS(teams=[team], free_agents=[], development_leagues=[])
    fo._release_expired_prospect_rights(NS(sim=NS(league=league), season_calendar_year=2027))
    assert team.prospect_pool == [signed] and signed.rights_team_id == "1"
    assert league.free_agents == [unsigned]


def test_hurt_free_agent_comes_off_the_old_clubs_injured_list():
    p = NS(id="a", player_id="a", name="Hurt", contract={"years_remaining": 0, "type": "STANDARD"}, retired=False)
    team = NS(team_id="1", roster=[], injured_reserve=[p], rfa_rights=[])
    league = NS(teams=[team], free_agents=[])
    ce._park_unsigned_player(p, team, league, 2027)
    assert team.injured_reserve == [] and league.free_agents == [p]


def test_promoted_prospect_lands_on_the_real_roster(monkeypatch):
    """Making room for him replaces ``team.roster``; he used to be added to the list that was thrown away."""
    import random

    from app.sim_engine import engine as eng

    vet, kid = NS(id="v", name="Vet"), NS(id="k", name="Kid")
    team = NS(team_id="1", roster=[vet], prospect_pool=[kid])
    sim = NS(league=NS(players=[], _age_balance_prune=None), _player_roster_age=lambda p: 21, _pipeline_log_buffer=[])
    monkeypatch.setattr(eng, "_make_room_before_promotion", lambda lg, t, p, y, r, **k: setattr(t, "roster", []))
    fn = next(c.__dict__["_promote_existing_player_from_pool"] for c in vars(eng).values()
              if isinstance(c, type) and "_promote_existing_player_from_pool" in c.__dict__)
    assert fn(sim, team, kid, 2027, random.Random(1), promoted_ages=[], promoted_potentials=[], age=21, potential=0.8)
    assert team.roster == [kid] and team.prospect_pool == []
