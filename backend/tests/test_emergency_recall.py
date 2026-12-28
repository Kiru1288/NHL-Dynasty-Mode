"""A CPU club too hurt to dress 18 skaters gets emergency cover, even at the cap."""
from types import SimpleNamespace

import services.cpu_roster_moves as M


def _p(i, pos, hurt=False, spc=True):
    c = {"type": "STANDARD", "cap_hit_m": 0.8, "aav_m": 0.8, "years_remaining": 1} if spc else None
    return SimpleNamespace(id=f"{pos}{i}", position=pos, contract=c, hurt=hurt, ovr_=60 + i % 20,
                           identity=SimpleNamespace(name=f"{pos}{i}", age=25), emergency_recall=False)


def _setup(monkeypatch):
    monkeypatch.setattr(M, "_healthy", lambda p: not p.hurt)
    monkeypatch.setattr(M, "_bucket", lambda p: "G" if p.position == "G" else "D" if p.position == "D" else "F")
    monkeypatch.setattr("services.contract_economy._player_ovr", lambda p: p.ovr_)
    monkeypatch.setattr("app.sim_engine.trades.trade_asset.player_holds_nhl_spc", lambda p: bool(p.contract))
    monkeypatch.setattr("app.sim_engine.economy.cap_engine.can_recall_player", lambda *a, **k: {"ok": False})
    ros = [_p(i, "C", hurt=i < 3) for i in range(14)] + [_p(i, "D", hurt=i < 2) for i in range(7)] + [_p(i, "G") for i in range(2)]
    ahl = [_p(i, "C") for i in range(50, 60)] + [_p(i, "D") for i in range(50, 56)] + [_p(99, "D", spc=False)]
    team = SimpleNamespace(team_id="1", abbreviation="TST", roster=ros, ahl_roster=ahl)
    s = SimpleNamespace(sim=SimpleNamespace(league=SimpleNamespace(teams=[team])), user_team_id="9", calendar_cursor=5, season_calendar_year=2027)
    return s, team


def test_a_capped_out_club_still_dresses_eighteen(monkeypatch):
    from app.sim_engine.economy.cap_engine import _is_active_roster_player

    s, t = _setup(monkeypatch)
    assert M._cover_short_benches(s) == 2
    able = [M._bucket(p) for p in M._dressable(t)]
    assert len(able) - able.count("G") == 18 and able.count("D") == 6
    cover = [p for p in t.roster if p.emergency_recall]
    assert len(cover) == 2 and all(p.contract for p in cover)
    assert not any(_is_active_roster_player(p) for p in cover)  # off the cap and the 23
    assert M._cover_short_benches(s) == 0


def test_the_cover_goes_back_when_the_club_is_healthy(monkeypatch):
    s, t = _setup(monkeypatch)
    M._cover_short_benches(s)
    for p in t.roster:
        p.hurt = False
    M._cover_short_benches(s)
    assert not any(p.emergency_recall for p in t.roster + t.ahl_roster)
    assert len(t.roster) == 23


def test_season_end_clears_every_emergency_recall(monkeypatch):
    s, t = _setup(monkeypatch)
    M._cover_short_benches(s)
    assert M.end_emergency_recalls(s) == 2
    assert not any(p.emergency_recall for p in t.roster + t.ahl_roster)
