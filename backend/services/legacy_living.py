"""Save-local recognition. All counters use completed games, never exhibition points."""
from random import Random
from services import legacy_hall as h

LABEL = {"pts":"points","g":"goals","a":"assists","gp":"games","w":"wins","so":"shutouts"}


def sync_numbers(s, lg):
    for team in h._teams(s):
        tid = h._tid(team)
        book = lg["retired_numbers"].setdefault(tid,{})
        for r in getattr(team,"retired_numbers",None) or []:
            if isinstance(r,dict) and str(r.get("number","")).isdigit():
                book.setdefault(str(r["number"]),{**r,"season":r.get("year") or r.get("season")})
        if not book:
            continue
        team.retired_numbers = [dict(r,number=int(n),year=r.get("season")) for n,r in book.items()]
        reserve(team,book)


def reserve(team,book,ahl=False):
    roster = getattr(team,"ahl_roster" if ahl else "roster",None) or []
    numbers = []
    for p in roster:
        for obj in (p,getattr(p,"identity",None)):
            for key in ("sweater_number","jersey_number","sweater","jersey","number"):
                value = str(getattr(obj,key,""))
                if value.isdigit():
                    numbers.append((h._pid(p),obj,key,value))
    used = set(book) | {x[-1] for x in numbers}
    changes = {}
    for pid,obj,key,n in numbers:
        if n in book and pid != str(book[n].get("player_id")):
            if pid not in changes:
                choices = [i for i in range(1,100) if str(i) not in used]
                if not choices:
                    continue
                changes[pid] = choices[0]
                used.add(str(choices[0]))
            try:
                setattr(obj,key,changes[pid])
            except (AttributeError,TypeError):
                continue


def home_dates(s,tid):
    from services.nhl_season_calendar import _regular_season_bounds
    start, end = _regular_season_bounds(int(s.season_calendar_year))
    cal = getattr(s,"nhl_calendar",[]) or []
    return sorted(cal[int(d)]["iso"] for d,slots in (getattr(s,"by_day",{}) or {}).items()
                  if int(getattr(s,"calendar_cursor",0)) <= int(d) < len(cal)
                  and start.isoformat() <= cal[int(d)]["iso"] <= end.isoformat()
                  and any(str(getattr(x,"home_id",None)) == tid for x in slots or []))


def schedule(s,tid,b):
    lg = h.ensure_legacy(s)
    pid,kind,iso = str(b.get("player_id","")),b.get("kind"),b.get("iso")
    pr = lg["players"].get(pid,{})
    dates = home_dates(s,tid)
    if iso not in dates or kind not in ("Retirement","Ring of Honour","AHL retirement"):
        raise ValueError("Choose a future home game and an honour.")
    if any(c["kind"]==kind and c["team_id"]==tid and c.get("player_id")==pid for c in lg.get("ceremonies",[])):
        raise ValueError("Already honoured or scheduled.")
    played = [x["season"] for x in pr.get("seasons",[]) if x.get("team_id")==tid]
    guests = [p.get("name") for k,p in lg["players"].items() if k!=pid and p.get("name")
              and any(x.get("team_id")==tid and x.get("season") in played for x in p.get("seasons",[]))]
    captains = {c["name"] for c in lg.get("captaincy",{}).get(tid,[]) if c.get("role")=="C" and c.get("name")}
    guests.sort(key=lambda name:name not in captains)
    name = pr.get("name")
    if kind=="AHL retirement":
        name = next((p["name"] for x in lg.get("farm",{}).values() for p in x["lines"] if p["player_id"]==pid and p["team_id"]==tid),None)
        if not name:
            raise ValueError("No archived affiliate games.")
    elif not played:
        raise ValueError("No archived games for this club.")
    ceremony = dict(kind=kind,iso=iso,team_id=tid,player_id=pid,name=name,guests=guests[:25] if b.get("invite") else [])
    if kind!="Ring of Honour":
        n = int(b.get("number"))
        if not 0<=n<=99:
            raise ValueError("Choose a number from 0 to 99.")
        if kind=="AHL retirement":
            book=lg.setdefault("farm_numbers",{}).setdefault(tid,{})
            if str(n) in book:
                raise ValueError("Number already retired.")
            book[str(n)] = dict(name=name,player_id=pid,season=s.season_calendar_year)
            reserve(h._team(s,tid),book,True)
        else:
            existing=lg["retired_numbers"].get(tid,{}).get(str(n))
            if not existing or str(existing.get("player_id"))!=pid:
                h.retire_number(s,tid,pid,n)
        ceremony["number"]=n
    lg.setdefault("ceremonies",[]).append(ceremony)
    s._brand_cache={}
    return ceremony


def announce(s,lg,sy,iso,kind,key,title,tid,pid=None,**extra):
    _,created=h._record_event(lg,kind,sy,key,iso=iso,team_ids=[tid],player_ids=[pid],
                              payload=dict(headline=title,**extra))
    if created:
        h._brand_wire(s,title,iso,tid)
        s.storyline_wire[-1]["calendar_iso"]=iso


def baseline(lg,sy):
    base,high={},{}
    for pid,pr in lg["players"].items():
        lines=[x for x in pr.get("seasons",[]) if x.get("season",sy)<sy and x.get("scope")=="regular"]
        base[pid]=h._career_totals([x for x in lines if not x.get("split")],pr.get("imported_seasons"))
        for r in lines:
            for tid in (["league"] if r.get("aggregate") else [r.get("team_id")] if r.get("split") else ["league",r.get("team_id")]):
                for stat in LABEL:
                    if not tid or not r.get(stat):
                        continue
                    k=f"{tid}:{stat}"
                    if r[stat]>high.get(k,{}).get("value",0):
                        high[k]=dict(value=r[stat],name=pr.get("name"),season=r["season"],player_id=pid)
    return dict(season=sy,base=base,high=high,watch=[],seen={})


def records(s,lg,sy,iso):
    state=lg.get("chase",{})
    if state.get("season")!=sy:
        h._import_career_lines(s,lg)
        state=lg["chase"]=baseline(lg,sy)
    watch=[]
    updates={}
    for pid,r in (getattr(s,"player_season_stats",{}) or {}).items():
        if not isinstance(r,dict) or not r.get("gp"):
            continue
        pid=str(r.get("player_id") or pid)
        tid=str(r.get("team_id") or "")
        name=r.get("name") or pid
        previous=state["seen"].get(pid,{})
        base=state["base"].get(pid,{})
        stats=h._GOALIE_MILESTONES if str(r.get("position")).startswith("G") else h._CAREER_MILESTONES
        split=dict(h._team_stat_slices(r) or []).get(tid,r)
        for stat,marks in stats:
            val=h._i(r.get(stat))
            for scope,current in (("career",val+base.get(stat,0)),("league",val),(tid,h._i(split.get(stat)))):
                record_key=f"{scope}:{stat}"
                best=state["high"].get(record_key,{})
                if scope!="career" and best:
                    if best["player_id"]==pid and best["season"]==sy:
                        best["value"]=max(best["value"], current)
                        continue
                    if current>best["value"]:
                        candidate=dict(value=current,name=name,player_id=pid,season=sy)
                        if current>updates.get(record_key,{}).get("value",0):
                            updates[record_key]=candidate
                targets=marks if scope=="career" else [best["value"]+1] if best else []
                for goal in targets:
                    left=goal-current
                    label="career milestone" if scope=="career" else ("league" if scope=="league" else "club")+" season record"
                    if 0<left<=10 and (scope=="career" or current>0):
                        watch.append(dict(player_id=pid,name=name,team_id=tid,stat=stat,label=label,
                                          value=current,target=goal,left=left,holder=best.get("name"),record_key=record_key))
                        break
                    if (previous or r.get("gp")==1) and previous.get(stat,0)<val and current-(val-previous.get(stat,0)) < goal <= current:
                        if scope=="career":
                            kind,key="career_milestone",(pid,stat,goal)
                        else:
                            kind,key="record_game",(sy,scope,stat,pid,goal)
                        box=next((x for x in reversed(getattr(s,"game_results",[]) or []) if x.get("calendar_iso")==iso
                                  and tid in (str(x.get("home_id")),str(x.get("away_id")))),{})
                        announce(s,lg,sy,iso,kind,key,f"{name} · {label} · {goal} {LABEL[stat]}",tid,pid,
                                 stat=stat,threshold=goal,name=name,previous=best,game_id=box.get("game_id"),
                                 matchup=[box.get("away_id"),box.get("home_id")])
        state["seen"][pid]={k:h._i(r.get(k)) for k in LABEL}
    state["high"].update(updates)
    state["watch"]=sorted([x for x in watch if x["record_key"] not in updates],key=lambda x:x["left"])


def after_day(s,iso):
    sy=int(s.season_calendar_year)
    if not iso:
        return
    lg=h.ensure_legacy(s)
    if iso==f"{sy+1}-02-01":
        from services.legacy_showcases import showcase
        showcase(s,sy,"NHL",s.player_season_stats,iso)
    if iso==f"{sy+1}-02-10":
        from services.ahl_league import sync_ahl_to_date
        sync_ahl_to_date(s,iso)
    sync_numbers(s,lg)
    for tid,book in lg.get("farm_numbers",{}).items():
        reserve(h._team(s,tid),book,True)
    champ=lg["seasons"].get(str(sy-1),{}).get("champion_id")
    if champ and not any(c.get("banner")==sy for c in lg.get("ceremonies",[])):
        dates=home_dates(s,champ)
        if dates:
            lg.setdefault("ceremonies",[]).append(dict(kind="Cup banner",team_id=champ,iso=dates[0],banner=sy,name=f"{sy} champions"))
    for c in lg.get("ceremonies",[]):
        if c["iso"]==iso:
            announce(s,lg,sy,iso,"ceremony",(iso,c["team_id"],c["kind"],c.get("player_id")),
                     c["kind"]+" · "+c["name"],c["team_id"],c.get("player_id"))
            if c["team_id"]==str(s.user_team_id) and hasattr(s, "pending_ui_popups"):
                from services.franchise_sim import _append_showcase_popup
                _append_showcase_popup(s, f"honour-{iso}-{c.get('player_id')}-{c['kind']}",
                    dict(kind="league_notice",title=c["kind"],season_label=iso,
                         message=c["name"]+" · "+(", ".join(c.get("guests",[])) or "A celebration in front of the home crowd.")))
            c["held"]=True
    if iso >= f"{sy}-10-08":
        records(s,lg,sy,iso)


def vote_chance(score):
    """One voter's yes: nothing below a 62 rating, about 3 in 4 at 90, near-certain at 97+."""
    return max(0.0,min(.97,(score-62)*.028))


def induction_chance(score):
    """Chance of 15+ yes votes out of 20 (the induction bar)."""
    from math import comb
    c=vote_chance(score)
    return sum(comb(20,k)*c**k*(1-c)**(20-k) for k in range(15,21))


def ballot(lg,pid,p):
    lines=h._counting_lines(p)
    reg=h._career_totals([r for r in lines if r.get("scope")=="regular"],p.get("imported_seasons"))
    po=h._career_totals([r for r in lines if r.get("scope")=="playoffs"])
    pos=str(p.get("position") or "")
    awards=sum(str(a.get("place")) in ("None","1") for a in p.get("awards",[]))
    cups=len(p.get("championships",[]))
    gp=reg.get("gp",0)
    if pos.startswith("G"):
        talent=reg.get("w",0)/6+po.get("w",0)/3
    else:
        talent=reg.get("pts",0)/(10 if "D" in pos else 16)+po.get("pts",0)/6
    stars=sum(x.get("league")=="NHL" and any(pid==a["player_id"] for t in x["teams"].values() for a in t)
              for x in lg.get("showcases",{}).values())
    rating=min(99,round(talent+min(18,gp/55)+awards*9+cups*5+stars*2+p.get("international_medals",0)*4))
    rating=max(rating,round(p.get("retirement_score",0)*.85))
    return dict(player_id=pid,name=p.get("name") or pid,score=rating,probability=max(1,min(99,round(100*induction_chance(rating)))),
                eligible=(p.get("retired_season") or 0)+3 if p.get("retired_season") else None,
                reasons=[f"{gp} GP",f"{reg.get('pts',0)} PTS",f"{reg.get('w',0)} W",f"{awards} awards",f"{cups} Cups",f"{stars} All-Star games"])


def elections(s,lg,sy):
    if str(sy) in lg.get("ballots",{}):
        return
    for r in getattr(s,"hall_of_fame_watch",[]) or []:
        p=lg["players"].get(str(r.get("player_id")))
        if p:
            p["retirement_score"]=h._i(r.get("score"))
    candidates=[ballot(lg,pid,p) for pid,p in lg["players"].items() if p.get("retired_season") and pid not in lg["hof"]]
    for role,groups in (("GM",gm_table(lg)),("Coach",gm_table(lg,True))):
        for row in groups:
            key=role+"-"+row["name"]
            if key not in lg["hof"] and row["seasons"]>=10:
                candidates.append(dict(player_id=key,name=row["name"],role=role,eligible=row["first"]+9,
                    score=min(99,row["cups"]*18+row["w"]//10),reasons=[str(row["cups"])+" Cups",str(row["w"])+" wins"]))
    votes=[]
    for c in candidates:
        if c["eligible"]>sy:
            continue
        pid=c["player_id"]
        rng=Random(f"vote:{sy}:{pid}")
        yes=vote_chance(c["score"])
        votes.append(dict(c,votes=sum(rng.random()<yes for _ in range(20)),first_ballot=c["eligible"]==sy))
    votes.sort(key=lambda c:(c["votes"],c["score"]),reverse=True)
    for i,c in enumerate(votes):
        pid=c["player_id"]
        c["inducted"]=i<6 and c["votes"]>=15
        if c["inducted"]:
            lg["hof"][pid]=dict(c,inducted_season=sy,source="ballot")
            announce(s,lg,sy,f"{sy+1}-06-30","hall_of_fame",(pid,),c["name"]+" inducted · "+", ".join(c["reasons"]),"",pid,name=c["name"])
    lg.setdefault("ballots",{})[str(sy)]=votes
    inducted = [x for x in votes if x["inducted"]]
    if inducted and hasattr(s, "pending_ui_popups"):
        from services.franchise_sim import _append_showcase_popup
        _append_showcase_popup(s, f"induction-{sy}", dict(kind="league_notice",title="Hall of Fame induction ceremony",
            season_label=h._season_label(sy),message=" · ".join(x["name"]+" — "+", ".join(x["reasons"]) for x in inducted)))


def gm_table(lg,coaches=False):
    rows={}
    for x in lg.get("management",{}).values():
        name=x["coach" if coaches else "gm"]
        if not name:
            continue
        row=rows.setdefault(name,dict(name=name,seasons=0,first=x["season"],w=0,l=0,otl=0,cups=0,clubs=[]))
        for k in ("w","l","otl","cups"):
            row[k]+=x[k]
        row["seasons"]+=1
        if x["team"] not in row["clubs"]:
            row["clubs"].append(x["team"])
    return sorted(rows.values(),key=lambda r:r["cups"]*100+r["w"]-r["l"],reverse=True)


def close_stage(s,lg,sy,stage,row):
    sync_numbers(s,lg)
    if stage in ("cup","rollover") and str(sy) not in lg.get("farm",{}):
        from services.ahl_league import sync_ahl_to_date
        from services.legacy_showcases import finish_ahl
        if getattr(s,"ahl_league",None) and s.ahl_league.get("season")==sy:
            sync_ahl_to_date(s,f"{sy+1}-04-19")
            finish_ahl(s,s.ahl_league)
    if stage=="retirements":
        elections(s,lg,sy)
    if stage!="rollover":
        return
    from services.franchise_sim import _team_nhl_payroll_m
    for tid,r in row.get("standings",{}).items():
        team=h._team(s,tid)
        user=tid==str(s.user_team_id)
        coach=getattr(s,"head_coach_name",None) if user else getattr(getattr(team,"head_coach",None),"name",None)
        gm=(getattr(s,"gm_name",None) or "Your GM") if user else getattr(getattr(team,"gm",None),"name",None) or h._abbr(team)+" front office"
        payroll=round(_team_nhl_payroll_m(team),2) if team else 0
        lg.setdefault("management",{})[f"{sy}:{tid}"]=dict(season=sy,team_id=tid,team=h._abbr(team),gm=gm,coach=coach,
            w=r["w"],l=r["l"],otl=r["otl"],cups=int(row.get("champion_id")==tid),rank=r["league_rank"],payroll=payroll,user=user)

