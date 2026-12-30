"""Read models for the Hall and small contextual links elsewhere in the game."""
from collections import defaultdict
from services import legacy_hall as h
from services.legacy_living import ballot, gm_table, home_dates


def profile(s,pid):
    lg=h.ensure_legacy(s)
    pr=lg["players"].get(pid) or h._blank_player(pid)
    current=(getattr(s,"player_season_stats",None) or {}).get(pid) or {}
    tid=str(current.get("team_id") or (pr.get("seasons") or [{}])[-1].get("team_id") or s.user_team_id)
    honors=[]
    for x in lg.get("showcases",{}).values():
        for group,team in x["teams"].items():
            for p in team:
                if p["player_id"]==pid:
                    honors.append(dict(season=x["season"],title=x["title"]+(" · MVP" if x["mvp"]==pid else ""),
                                       team=p["team"],group=group))
    for x in lg.get("farm",{}).values():
        honors.extend(dict(season=x["season"],**a) for a in x["awards"] if a.get("player_id")==pid)
        if any(r["player_id"]==pid and r["team_id"]==x["champion"] for r in x["lines"]):
            honors.append(dict(season=x["season"],title="Calder Cup",team=next(t["name"] for t in x["teams"] if t["team_id"]==x["champion"])))
    for x in lg.get("farm_leaders",{}).get(pid,[]):
        honors.append(dict(season=x["season"],title=("AHL captain" if x["letter"]=="C" else "AHL alternate captain"),team=x["team"]))
    for a in pr.get("awards",[]):
        if str(a.get("place")) in ("None","1"):
            honors.append(dict(season=a["season"],title=a["award"]))
    honors.extend(dict(season=y,title="Stanley Cup") for y in pr.get("championships",[]))
    honors.extend(pr.get("medals",[]))
    metric="w" if str(current.get("position") or pr.get("position")).startswith("G") else "pts"
    ranks=defaultdict(int)
    for k,_,r in h._all_lines(lg,tid):
        if r.get("scope")=="regular":
            ranks[k]+=h._i(r.get(metric))
    value=ranks.get(pid,0)
    rank=1+sum(v>value for v in ranks.values()) if value else None
    from services.legacy_careers import career
    return dict(story=career(s,pid,lg),honors=sorted(honors,key=lambda a:a.get("season") or 0,reverse=True),
                hof=lg["hof"].get(pid),projection=ballot(lg,pid,pr),rank=rank,stat=metric,team=h._abbr(h._team(s,tid)),
                watch=[r for r in lg.get("chase",{}).get("watch",[]) if r["player_id"]==pid],
                events=[e["payload"]["headline"] for e in lg["events"].values() if pid in e["player_ids"] and e["payload"].get("headline")][-8:])


def farm(lg,tid):
    totals=defaultdict(lambda:dict(gp=0,pts=0,g=0,w=0))
    clubs=defaultdict(set)
    years=[]
    for x in lg.get("farm",{}).values():
        years.append({**{k:v for k,v in x.items() if k!="lines"},"roster":[p for p in x["lines"] if p["team_id"]==tid]})
        for p in x["lines"]:
            key=(p["team_id"],p["player_id"])
            t=totals[key]
            for stat in ("gp","pts","g","w"):
                t[stat]+=p[stat]
            t.update({k:p[k] for k in ("player_id","name","pos","team")})
            t.setdefault("first",x["season"])
            clubs[p["team_id"]].add(p["player_id"])
    ratings=[]
    for team,ids in clubs.items():
        ready=0
        for pid in ids:
            t=totals[team,pid]
            nhl=h._career_totals([r for r in h._counting_lines(lg["players"].get(pid,{}))
                                  if r["season"]>=t["first"] and r.get("scope")=="regular"])
            t.update(nhl_gp=nhl.get("gp",0),nhl_pts=nhl.get("pts",0),nhl_w=nhl.get("w",0))
            ready+=int(t["nhl_gp"]>=41)
        ratings.append(dict(name=totals[team,pid]["team"],players=len(ids),graduates=ready,pct=round(100*ready/len(ids),1)))
    return dict(years=years[::-1],development=sorted(ratings,key=lambda r:-r["pct"]),
                players=[v for (k,pid),v in totals.items() if k==tid],numbers=lg.get("farm_numbers",{}).get(tid,{}))


def eras(lg,tid):
    years=sorted(lg["seasons"].values(),key=lambda x:x["season"])
    picks={p["player_id"] for y in years for p in y.get("draft",[]) if p.get("team_id")==tid}
    rosters=defaultdict(list)
    for pid,p,r in h._all_lines(lg,tid):
        if r.get("scope")=="regular":
            rosters[r["season"]].append(dict(player_id=pid,name=p.get("name"),pos=p.get("position"),gp=r.get("gp"),
                                              pts=r.get("pts",0),w=r.get("w",0),homegrown=pid in picks))
    out=[]
    for y in years:
        sy=y["season"]
        r=y.get("standings",{}).get(tid)
        if not r:
            continue
        tags=[]
        recent=[x for x in years if sy-4<=x["season"]<=sy]
        cups=sum(x.get("champion_id")==tid for x in recent)
        won=y.get("champion_id")==tid
        if won and cups>=3:
            tags.append("Dynasty")
        if r["w"]>=60:
            tags.append("Superteam")
        if sum(p["homegrown"] and (p["pts"]>=80 or p["w"]>=35) for p in rosters[sy])>=3:
            tags.append("Golden generation")
        if won and r["league_rank"]>=12:
            tags.append("Cinderella run")
        if not cups and y.get("finalist_id")==tid and sum(x.get("finalist_id")==tid for x in recent)>=2:
            tags.append("Lost dynasty")
        if won and any(x.get("standings",{}).get(tid,{}).get("league_rank")==len(x.get("standings",{})) for x in recent[:-1]):
            tags.append("Rebuilding masterpiece")
        if r["league_rank"]==1 and r.get("playoff_round_reached")==1 and not won:
            tags.append("Historic collapse")
        games=[g for series in y.get("playoff_series",[]) for g in series.get("games",[]) if tid in (g["home_id"],g["away_id"])]
        if tags or won or games:
            players=sorted(rosters[sy],key=lambda p:p["pts"]+2*p["w"],reverse=True)
            out.append(dict(season=sy,tags=tags,champion=won,record=r,roster=players,games=games,
                story=f"Ranked #{r['league_rank']} with {r['w']} wins. "+(f"{cups} Cup wins in five seasons. " if cups else "")+
                      (f"{players[0]['name']} led the team with {players[0]['pts']} points." if players and not players[0]["w"] else "")))
    return out[::-1]


def trees(lg,tid,s=None):
    trades=sorted(lg["trades"].values(),key=lambda x:(x.get("season") or 0,x.get("iso") or ""))
    # Drafts archived before the owner was recorded: take the original owner from the save's draft results.
    owners={str(r.get("prospect_id")):str(r.get("original_owner_team_id") or "") for r in (getattr(s,"draft_results_archive",None) or [])
            if isinstance(r,dict) and r.get("prospect_id")}
    picks=[dict(p,original_team_id=p.get("original_team_id") or owners.get(str(p.get("player_id")),""))
           for y in lg["seasons"].values() for p in y.get("draft",[])]
    def pickkey(p):
        return (h._i(p.get("draft_year") or p.get("season")),h._i(p.get("round")),str(p.get("original_team_id") or ""))
    def branch(i,club,depth,seen):
        t=trades[i]
        nodes=[]
        for a in t.get("players",[])+t.get("picks",[]):
            if a.get("to_team_id")!=club:
                continue
            pid=a.get("player_id")
            label=a.get("name") or a.get("label") or f"{a.get('season')} round {a.get('round')}"
            key=pickkey(a)
            pick=None
            if not pid and all(key):
                pick=next((p for p in picks if pickkey(p)==key and p.get("team_id")==club),None)
                if pick:
                    pid=pick["player_id"]
                    label+=" → "+str(pick["name"])
            nxt=None
            if depth<12:
                for j in range(i+1,len(trades)):
                    if any(m.get("from_team_id")==club and ((pid and m.get("player_id")==pid) or
                           (not pid and all(key) and pickkey(m)==key)) for m in trades[j]["players"]+trades[j]["picks"]):
                        nxt=j
                        break
            p=lg["players"].get(pid,{})
            lines=[r for r in p.get("seasons",[]) if r.get("team_id")==club and r.get("scope")=="regular"
                   and r["season"]>=(t.get("season") or 0) and (nxt is None or r["season"]<=(trades[nxt].get("season") or 0))]
            totals=h._career_totals(lines)
            cups=sum(r["season"] in p.get("championships",[]) and lg["seasons"].get(str(r["season"]),{}).get("champion_id")==club for r in lines)
            value=round(totals.get("gp",0)*.1+totals.get("pts",0)+totals.get("w",0)*2+cups*50,1)
            kids=[]
            if nxt is not None and nxt not in seen:
                seen.add(nxt)
                kids=branch(nxt,club,depth+1,seen)
            nodes.append(dict(label=label,player_id=pid,gp=totals.get("gp",0),pts=totals.get("pts",0),w=totals.get("w",0),
                              cups=cups,value=value,children=kids,next=trades[nxt].get("headline") if nxt is not None else None))
        return nodes
    def total(nodes):
        return sum(n["value"]+total(n["children"]) for n in nodes)
    result=[]
    for i,t in enumerate(trades):
        if tid not in t["teams"]:
            continue
        sides=[]
        for club in t["teams"]:
            nodes=branch(i,club,0,set())
            value=round(total(nodes),1)
            sides.append(dict(team_id=club,nodes=nodes,value=value))
        sides.sort(key=lambda x:-x["value"])
        if len(sides)<2:
            continue
        delta=round(next(x["value"] for x in sides if x["team_id"]==tid)-max(x["value"] for x in sides if x["team_id"]!=tid),1)
        result.append(dict(title=t.get("headline") or t["trade_id"],date=t.get("iso") or t.get("season"),season=t.get("season"),sides=sides,
             delta=delta,grade="Pending" if not sides[0]["value"] else "A" if delta>=100 else "B" if delta>0 else "C" if delta==0 else "D" if delta>-100 else "F"))
    return result[::-1]


def preview(s,tid):
    lg=h.ensure_legacy(s)
    iso=h._today_iso(s) or ""
    events=list(lg["events"].values())
    return dict(watch=lg.get("chase",{}).get("watch",[])[:100],
        today=[x for x in events if x.get("iso") and x["iso"]<iso and x["iso"][5:]==iso[5:] and x["iso"][:4]!=iso[:4]][-6:],
        latest=[x for x in events if x.get("payload",{}).get("headline")][-8:][::-1],
        ceremonies=[c for c in lg.get("ceremonies",[]) if c["team_id"]==tid],
        numbers=lg["retired_numbers"].get(tid,{}))


def view(s,tid,page):
    lg=h.ensure_legacy(s)
    if page=="careers":
        from services.legacy_careers import careers
        return careers(s,tid)
    if page=="farm":
        return farm(lg,tid)
    if page=="stars":
        return dict(events=list(lg.get("showcases",{}).values())[::-1])
    if page=="trees":
        return dict(trades=trees(lg,tid,s))
    if page=="gm":
        years=sorted((x for x in lg.get("management",{}).values() if x.get("user")),key=lambda x:x["season"])
        drafts=h.draft_history(s)["classes"]
        selected={(x["season"],x["team_id"]) for x in years}
        picks=[p for x in drafts for p in x["picks"] if (x["season"],p["team_id"]) in selected]
        deals=sorted([x for t in {x["team_id"] for x in years} for x in trees(lg,t,s)
                      if (x["season"],t) in selected],key=lambda x:x["delta"])
        careers=gm_table(lg)
        for i,x in enumerate(years):
            last=years[i-1] if i and years[i-1]["team_id"]==x["team_id"] else None
            x["improvement"]=last["rank"]-x["rank"] if last else None
            x["payroll_efficiency"]=round((2*x["w"]+x["otl"])/x["payroll"],2) if x["payroll"] else None
        return dict(rows=careers,years=years,picks=len(picks),regulars=sum(p.get("nhl_gp",0)>=200 for p in picks),
                    stars=[p for p in picks if p.get("nhl_pts",0)>=500 or p.get("nhl_w",0)>=200],
                    best=deals[-1] if deals else None,worst=deals[0] if deals else None)
    if page=="ballot":
        return dict(votes=lg.get("ballots",{}),inductees=list(lg["hof"].values()),
            waiting=[ballot(lg,k,p) for k,p in lg["players"].items() if p.get("retired_season") and k not in lg["hof"]])
    if page=="museum":
        fr=lg["franchises"].get(tid,{})
        years=eras(lg,tid)
        return dict(eras=years,looks=fr.get("identity_versions",[]),captains=lg["captaincy"].get(tid,[]),
            trophies=[a for y in lg["seasons"].values() for a in y.get("awards",[]) if str(a.get("team_id"))==tid],
            pucks=[e for e in lg["events"].values() if e.get("type") in ("career_milestone","record_game") and tid in e["team_ids"]])
    if page=="honour":
        names={pid:p.get("name") for pid,p in lg["players"].items() if any(r.get("team_id")==tid for r in p.get("seasons",[]))}
        affiliates={r["player_id"]:r["name"] for x in lg.get("farm",{}).values() for r in x["lines"] if r["team_id"]==tid}
        return dict(**preview(s,tid),dates=home_dates(s,tid),names=names,affiliates=affiliates)
    return preview(s,tid)

