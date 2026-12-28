from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch
import pickle
import pytest
from fastapi import HTTPException
from services import legacy_hall as hall, legacy_living as living, legacy_showcases as stars, legacy_views as views
from services import live_ai_booth


def league():
    clubs = [NS(team_id=k,abbreviation=k,roster=[],city=k,name=k) for k in ("TOR","EDM","CAR","BOS")]
    s=NS(sim=NS(league=NS(teams=clubs)),team_by_id={t.team_id:t for t in clubs},season_calendar_year=2026,
         user_team_id="TOR",season_history=[],shown_event_keys=set(),pending_ui_popups=[],calendar_cursor=0,
         by_day={0:[NS(home_id="TOR")]},nhl_calendar=[{"iso":"2026-10-10"}],game_results=[])
    s.player_season_stats={t.team_id+str(n):dict(team_id=t.team_id,parent_abbr=t.team_id,name=t.team_id+str(n),
        position=pos,gp=30,team=t.name,age=22,g=10,pts=n+10,goals=10,points=n+10) for t in clubs
        for n,pos in enumerate(["G","G","D","D","D"]+["C"]*10)}
    return s


@pytest.mark.parametrize("sy,expected",[(2024,False),(2025,False),(2026,True),(2027,False),(2028,True),(2029,False)])
def test_showcase_breaks_and_archive(sy,expected):
    s=league()
    s.season_calendar_year=sy
    for _ in range(2):
        event=stars.showcase(s,sy,"NHL",s.player_season_stats,f"{sy+1}-02-01")
        assert bool(event)==expected
        classic=stars.showcase(s,sy,"AHL",s.player_season_stats,f"{sy+1}-02-10")
        assert len(classic["games"])==7 and len(classic["skills"])==7
    assert len(s.pending_ui_popups)==1+expected
    saved=pickle.loads(pickle.dumps(s))
    assert any(x["title"].startswith("AHL All-Star Classic") for x in views.profile(saved,classic["mvp"])["honors"])


def test_ceremony_reserves_number_and_runs_once():
    s=league()
    lg=hall.ensure_legacy(s)
    lg["players"]["old"]=dict(name="Veteran",seasons=[dict(team_id="TOR",season=2025)])
    p=NS(id="new",jersey_number=12)
    s.team_by_id["TOR"].roster=[p]
    b=dict(kind="Retirement",player_id="old",number=12,iso="2026-10-10")
    living.schedule(s,"TOR",b)
    assert p.jersey_number!=12
    with pytest.raises(ValueError):
        living.schedule(s,"TOR",b)
    for _ in range(2):
        living.after_day(s,b["iso"])
    assert lg["ceremonies"][0]["held"]
    assert len(s.pending_ui_popups)==1


def test_milestone_day_and_induction_wait():
    s=league()
    lg=hall.ensure_legacy(s)
    p=lg["players"]["TOR6"]=dict(name="Test",position="C",seasons=[],imported_seasons=[dict(pts=483,gp=700)])
    living.records(s,lg,2026,"2026-10-10")
    assert any(x["target"]==500 and x["left"]==1 for x in lg["chase"]["watch"])
    s.player_season_stats["TOR6"]["pts"]+=1
    living.records(s,lg,2026,"2026-10-11")
    assert any(e["iso"]=="2026-10-11" and e["type"]=="career_milestone" for e in lg["events"].values())
    p.update(retired_season=2026,awards=[{"place":1}]*10)
    for sy in range(2026,2030):
        living.elections(s,lg,sy)
    assert not lg["ballots"]["2028"]
    assert lg["ballots"]["2029"][0]["first_ballot"]


def test_affiliate_honours_persist_without_nhl_stats():
    s=league()
    teams={k:dict(name=k,team_id=k,gp=30,w=15,pts=30,gf=100,ga=85) for k in s.team_by_id}
    st=dict(season=2026,players=s.player_season_stats,teams=teams)
    stars.finish_ahl(s,st)
    stars.finish_ahl(s,st)
    y=views.farm(s.legacy,"TOR")["years"][0]
    assert sum(a["title"]=="AHL First All-Star Team" for a in y["awards"])==6
    assert any(a["title"]=="Les Cunningham Award" for a in y["awards"])
    assert any("Bastien" in a["title"] for a in y["awards"])
    assert not s.legacy["hof"]


def test_broadcast_requires_config_and_never_returns_key(monkeypatch):
    monkeypatch.delenv("NHL_AI_BOOTH",raising=False)
    args=("v=0\r\nm=audio 9","http://localhost:3000","127.0.0.1")
    with pytest.raises(HTTPException) as err:
        live_ai_booth.answer(*args)
    assert err.value.status_code==503
    monkeypatch.setenv("NHL_AI_BOOTH","1")
    monkeypatch.setenv("OPENAI_API_KEY","server-secret")
    with pytest.raises(HTTPException):
        live_ai_booth.answer(args[0],"https://example.com",args[2])
    with patch.object(live_ai_booth,"HTTPSConnection") as mock:
        mock.return_value.getresponse.return_value=MagicMock(status=201)
        mock.return_value.getresponse.return_value.read.return_value=b"v=0"
        assert live_ai_booth.answer(*args)=={"sdp":"v=0"}
        assert b"server-secret" not in mock.return_value.request.call_args.args[2]
        assert mock.return_value.close.called



def test_new_club_record_changes_next_target():
    s=league()
    lg=hall.ensure_legacy(s)
    lg["players"]["retired"]=dict(name="Former leader", seasons=[
        dict(team_id="TOR",season=2025,scope="regular",pts=30,gp=50,source="simulated")])
    living.records(s,lg,2026,"2026-10-10")
    s.player_season_stats["TOR6"].update(pts=31)
    living.records(s,lg,2026,"2026-10-11")
    assert lg["chase"]["high"]["TOR:pts"]["value"]==31
    living.records(s,lg,2026,"2026-10-12")
    assert any(x["player_id"]=="TOR14" and x["target"]==32 for x in lg["chase"]["watch"])


def test_trade_tree_follows_a_pick_into_a_second_trade():
    s=league()
    lg=hall.ensure_legacy(s)
    lg["trades"]={"1":dict(trade_id="1",season=2026,teams=["TOR","CAR"],players=[],
        picks=[dict(season=2027,round=1,original_team_id="CAR",to_team_id="TOR")]),
        "2":dict(trade_id="2",season=2028,teams=["TOR","EDM"],picks=[],players=[
            dict(player_id="p",from_team_id="TOR",to_team_id="EDM"),
            dict(player_id="return",from_team_id="EDM",to_team_id="TOR")])}
    lg["seasons"]["2026"]=dict(draft=[dict(draft_year=2027,round=1,original_team_id="CAR",
        team_id="TOR",player_id="p",name="Prospect")])
    trade=views.trees(lg,"TOR")[-1]
    branch=trade["sides"][0]["nodes"][0]
    assert branch["player_id"]=="p"
    assert branch["children"][0]["player_id"]=="return"
