"""Generated leagues open on the game's own rating scale, with every club between the floor and the cap."""
from services import generated_scale as gs


def test_curves_only_go_up_and_keep_the_order():
    for curve in (gs.NHL, gs.AHL, gs.FREE):
        ys = [gs._at(curve, x / 2) for x in range(80, 199)]
        assert ys == sorted(ys)
        assert all(gs._at(curve, x / 2) >= x / 2 - 0.01 for x in range(80, 199))


def test_a_new_generated_league_is_legal_and_strong_enough():
    from services import contract_economy as ce
    from services import franchise_sim as fs

    s = fs.start_franchise(team_query="Boston", head_coach_name="T", coach_archetype="balanced", seed=11,
                           player_universe="generated", warm_draft_cache=False)
    ovr = []
    for t in s.team_by_id.values():
        snap = ce.get_team_cap_snapshot_full(t, s.sim.league, s.sim, season_year=int(s.season_calendar_year))
        assert snap["lower_limit_m"] <= snap["total_cap_hit_m"] <= snap["upper_limit_m"] + 0.01, t.abbreviation
        ovr += [fs._player_display_ovr99(p) for p in t.roster]
    assert 81 <= sum(ovr) / len(ovr) <= 85
