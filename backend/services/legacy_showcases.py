"""Exhibitions never enter league standings or regular-season player lines."""
from itertools import combinations
from random import Random
from services import legacy_hall as hall

DIVISIONS = {
    "Atlantic": "FLA NYR WSH PHI BOS STL PIT",
    "North": "OTT CBJ NYI MTL BUF TBL TOR NJD",
    "Central": "CAR DET MIN WPG NSH CHI DAL",
    "Pacific": "VAN EDM CGY SEA COL VGK LAK ANA SJS UTA ARI",
}
NHL = {"East": "BOS BUF CAR CBJ DET FLA MTL NJD NYI NYR OTT PHI PIT TBL TOR WSH",
       "West": "ANA ARI CGY CHI COL DAL EDM LAK MIN NSH SEA SJS STL UTA VAN VGK WPG"}
SKILLS = ("Puck Control Relay", "Fastest Skater", "Rapid Fire", "Hardest Shot",
          "Accuracy Shooting", "Pass and Score", "Breakaway Relay")


def score(p):
    if p["pos"] == "G":
        sa = p["sa"]
        return (p["wins"] + p["so"] * 2 + (sa * .91 - p["ga"]) * .8)
    return p["pts"] * (1.32 if p["pos"] == "D" else 1) + p["g"] * .16 + p["pm"] * .12


def players(session, stats, ahl):
    for pid, r in stats.items():
        if not isinstance(r, dict) or not r.get("gp"):
            continue
        tid = str(r.get("team_id") or "")
        t = hall._team(session, tid)
        abbr = r.get("parent_abbr") or hall._abbr(t)
        pos = str(r.get("pos") or r.get("position") or "F").upper()
        pos = "G" if pos.startswith("G") else "D" if "D" in pos else "F"
        def n(*keys):
            return next((hall._i(r[k]) for k in keys if r.get(k) is not None), 0)
        yield dict(player_id=str(r.get("player_id") or pid), name=r.get("name") or str(pid),
                   team_id=tid, team=r.get("team") if ahl else abbr, abbr=abbr, pos=pos,
                   gp=n("gp"), g=n("goals","g"), pts=n("points","pts") or n("g")+n("a"),
                   wins=n("wins","w"), so=n("shutouts","so"), pim=n("pim"), pm=n("plus_minus","pm"),
                   sa=n("shots_against","goalie_shots_against"), ga=n("goals_against","ga","goalie_ga"),
                   age=n("age"), is_user=tid == str(session.user_team_id))


def roster(pool, size):
    ranked = sorted(pool, key=lambda p: (-score(p), p["player_id"]))
    selected = []
    for pos, count in (("G",2), ("D",3), ("F",size-5)):
        selected.extend([p for p in ranked if p["pos"] == pos][:count])
    return (selected + [p for p in ranked if p not in selected and p["pos"] != "G"])[:size]


def showcase(s, sy, league, stats, iso):
    from services.nhl_season_calendar import _all_star_window
    ahl = league == "AHL"
    start, end = _all_star_window(sy)
    if not ahl and not start.isoformat() <= iso <= end.isoformat():
        return
    lg = hall.ensure_legacy(s)
    book = lg.setdefault("showcases", {})
    key = f"{league}-{sy}"
    if key in book:
        return book[key]
    groups = DIVISIONS if ahl else NHL
    real = None
    if not ahl:
        try:
            from services.allstar import weekend

            real = weekend(s)                              # the weekend the GM saw (services/allstar.py) is the one in the books
        except Exception:
            import logging

            logging.getLogger(__name__).warning("all-star weekend not played", exc_info=True)
    if real:
        data = dict(title="NHL All-Star weekend", league=league, season=sy, iso=iso, **real)
        book[key] = data
        hall._record_event(lg, "showcase", sy, (key,), iso=iso, player_ids=[p["player_id"] for v in real["teams"].values() for p in v],
                           team_ids=sorted({p["team_id"] for v in real["teams"].values() for p in v}),
                           payload={"headline": f"NHL All-Star weekend · {real['winner']} win · MVP {real['mvp_name']}"})
        return data
    pools = {k: [] for k in groups}
    for p in players(s, stats, ahl):
        group = next((k for k,v in groups.items() if p["abbr"] in v.split()), None)
        if not group:
            group = list(groups)[sum(map(ord,p["team_id"])) % len(groups)]
        pools[group].append(p)
    teams = {k: roster(v,12) for k,v in pools.items() if v}
    if len(teams) < 2:
        return
    rng = Random(key + str(getattr(s, "seed", 0)))
    games, skills = [], []
    wins = dict.fromkeys(teams, 0)
    diff = dict.fromkeys(teams, 0)
    def game(a,b,final=False):
        x,y = (rng.randint(1,5) if ahl else rng.randint(3,9) for _ in range(2))
        if x == y:
            if rng.randrange(2):
                x += 1
            else:
                y += 1
        winner = a if x > y else b
        wins[winner] += 1
        diff[a] += x-y
        diff[b] += y-x
        games.append(dict(a=a,b=b,x=x,y=y,final=final))
        for team, goals in ((a,x),(b,y)):
            skaters = [p for p in teams[team] if p["pos"] != "G"] or teams[team]
            for p in rng.choices(skaters, weights=[max(1,score(p)) for p in skaters], k=goals):
                p["exhibition_goals"] = p.get("exhibition_goals",0)+1
        return winner
    for a,b in combinations(teams,2):
        winner = game(a,b,not ahl)
    if ahl:
        a,b = sorted(teams,key=lambda t:(wins[t],diff[t]),reverse=True)[:2]
        winner = game(a,b,True)
        for skill in SKILLS:
            skills.append({"event":skill,"winner":rng.choice(["East","West"])})
    mvp = max(teams[winner], key=lambda p:p.get("exhibition_goals",0))
    title = "AHL All-Star Classic" if ahl else "NHL All-Star Game"
    data = dict(title=title,league=league,season=sy,iso=iso,teams=teams,games=games,skills=skills,
                winner=winner,mvp=mvp["player_id"],mvp_name=mvp["name"])
    book[key] = data
    selected = [p for v in teams.values() for p in v]
    headline = f"{title} · {winner} win · MVP {mvp['name']}"
    hall._record_event(lg,"showcase",sy,(key,),iso=iso,player_ids=[p["player_id"] for p in selected],
                       team_ids=sorted({p["team_id"] for p in selected}),payload={"headline":headline})
    from services.franchise_sim import _append_showcase_popup
    g = games[-1]
    _append_showcase_popup(s,key,dict(kind="allstar_game",title=title,season_label=str(sy+1),
        team_a_label=g["a"],team_b_label=g["b"],team_a_score=g["x"],team_b_score=g["y"],
        team_a=teams[g["a"]],team_b=teams[g["b"]],user_allstars=[p["name"] for p in selected if p["is_user"]],
        mvp=mvp["name"],skills=skills,games=games))
    return data


def finish_ahl(s, st):
    """Archive affiliate splits before the rolling ledger expires. Play a separate seeded Cup bracket."""
    from services.ahl_league import _remaining_affiliate_stint, _play_game
    lg = hall.ensure_legacy(s)
    sy = st["season"]
    archive = lg.setdefault("farm", {})
    if str(sy) in archive or not st["teams"]:
        return
    rows = list(players(s,st["players"],True))
    if not rows:
        return
    awards, lines = [], []
    def give(title, pool, metric=score):
        if pool:
            p = max(pool, key=metric)
            awards.append(dict(title=title, **{k:p.get(k) for k in ("player_id","name","team","team_id")}))
    def subset(pos):
        return [p for p in rows if p["pos"] == pos]
    sk = subset("F")+subset("D")
    goalies = subset("G")
    teams = sorted(st["teams"].values(), key=lambda t:(t["pts"],t["w"],t["gf"]-t["ga"]), reverse=True)
    prior = set(lg.setdefault("farm_veterans", []))
    rookies = [p for p in rows if p["player_id"] not in prior and 0 < p["age"] <= 23]
    give("Les Cunningham Award",rows)
    give("John B. Sollenberger Trophy",sk,lambda p:(p["pts"],p["g"],-p["gp"]))
    give("Willie Marshall Award",sk,lambda p:(p["g"],-p["gp"]))
    give("Eddie Shore Award",subset("D"))
    give("Aldege “Baz” Bastien Memorial Award",goalies)
    give("Dudley (Red) Garrett Memorial Award",rookies)
    give("Fred T. Hunt Memorial Award",rows,lambda p:(p["gp"]-p["pim"],score(p)))
    nominees = []
    for club in teams:
        pool = [p for p in rows if p["team_id"] == club["team_id"]]
        for p in pool:
            rng = Random(f"community:{sy}:{p['player_id']}")
            p["visits"] = sum(rng.random() < .16 for _ in range(p["gp"]))
        if pool:
            nominees.append(max(pool, key=lambda p:p["visits"]))
    if nominees:
        winner = max(nominees, key=lambda p:p["visits"])
        give("Yanick Dupré Memorial Award", [winner])
        awards[-1]["visits"] = winner["visits"]
    for title, pool in (("First All-Star Team",rows),("Second All-Star Team",rows),("All-Rookie Team",rookies)):
        for pos,count in (("G",1),("D",2),("F",3)):
            group = sorted([p for p in pool if p["pos"]==pos],key=score,reverse=True)
            i = count if title.startswith("Second") else 0
            for p in group[i:i+count]:
                give("AHL "+title,[p])
    low = min(teams,key=lambda t:t["ga"]/max(1,t["gp"]))
    for p in rows:
        r = st["players"][p["player_id"]]
        for stint in list(r.get("finished_affiliate_stints",[]))+[_remaining_affiliate_stint(r)]:
            if stint["gp"]:
                lines.append(dict(player_id=p["player_id"], name=p["name"],pos=p["pos"],team_id=stint["team_id"],
                    team=stint["team"],gp=stint["gp"],pts=stint["goals"]+stint["assists"],g=stint["goals"],w=stint["wins"]))
                if p["pos"]=="G" and stint["team_id"]==low["team_id"] and stint["gp"]>=25:
                    give("Harry “Hap” Holmes Memorial Award",[{**p,"team":low["name"],"team_id":low["team_id"]}])
    clubs = {hall._tid(t):t for t in hall._teams(s)}
    top = teams[0]
    coach = getattr(clubs.get(top["team_id"]),"ahl_head_coach",None)
    for title,name in (("Macgregor Kilpatrick Trophy",top["name"]),("Louis A.R. Pieri Memorial Award",getattr(coach,"name",None) or top["name"]+" head coach")):
        awards.append(dict(title=title,name=name,team_id=top["team_id"],team=top["name"]))
    bracket, post = [], dict(season=sy,players={},teams={})
    seeds = [t["team_id"] for t in teams if t["team_id"] in clubs and getattr(clubs[t["team_id"]],"ahl_roster",None)][:16]
    seeds = seeds[:2**(len(seeds).bit_length()-1)] if seeds else []
    while len(seeds)>1:
        advance = []
        for h,a in zip(seeds[:len(seeds)//2],reversed(seeds)):
            before = {k:post["teams"].get(k,{}).get("gf",0) for k in (h,a)}
            _play_game(s,post,clubs[h],clubs[a],f"{sy+1}-05-{17-len(seeds):02}")
            x,y = [post["teams"].get(k,{}).get("gf",0)-before[k] for k in (h,a)]
            # AHL games always end with a winner (OT or shootout). If one ever ties, the higher seed goes through.
            advance.append(a if y>x else h)
            bracket.append(dict(home=h,away=a,x=x,y=y))
        seeds=advance
    champ = seeds[0] if seeds and bracket else None
    if champ:
        name = st["teams"][champ]["name"]
        awards.append(dict(title="Calder Cup",name=name,team=name,team_id=champ))
        give("Jack A. Butterfield Trophy",list(players(s,post["players"],True)))
    # Who wore the letters on each farm club: history, dossiers and NHL captaincy evidence.
    leaders = {}
    names = {p["player_id"]: p["name"] for p in rows}
    for tid, row in (getattr(s, "ahl_leadership", None) or {}).items():
        if not isinstance(row, dict) or not row.get("captain_id"):
            continue
        team_name = (st["teams"].get(tid) or {}).get("name") or tid
        letters = [(row["captain_id"], "C")] + [(a, "A") for a in (row.get("alternate_ids") or [])[:2]]
        leaders[tid] = [dict(player_id=str(pid), name=names.get(str(pid), str(pid)), letter=let) for pid, let in letters]
        for pid, let in letters:
            book = lg.setdefault("farm_leaders", {}).setdefault(str(pid), [])
            if not any(x.get("season") == sy and x.get("team_id") == tid for x in book):
                book.append(dict(season=sy, team_id=tid, team=team_name, letter=let))
    # Award winners and young Calder Cup champions carry a development lift into next season.
    lift = {}
    for a in awards:
        if a.get("player_id") and a["title"] not in ("Macgregor Kilpatrick Trophy", "Louis A.R. Pieri Memorial Award", "Calder Cup"):
            lift[str(a["player_id"])] = max(lift.get(str(a["player_id"]), 1.0), 1.03 if "Team" in a["title"] else 1.05)
    if champ and champ in clubs:
        for p in list(getattr(clubs[champ], "ahl_roster", None) or []):
            lift[hall._pid(p)] = max(lift.get(hall._pid(p), 1.0), 1.04)
    s.ahl_award_growth = lift
    try:
        from app.sim_engine.world import morale as wm
        winners = {str(a.get("player_id")) for a in awards if a.get("player_id")}
        champs = {hall._pid(p) for p in (getattr(clubs.get(champ), "ahl_roster", None) or [])} if champ else set()
        for team in clubs.values():
            for p in list(getattr(team, "ahl_roster", None) or []):
                pid = hall._pid(p)
                d = (2.0 if pid in winners else 0.0) + (3.0 if pid in champs else 0.0)
                if d:
                    wm.push_to_psych(p, min(100.0, float(wm.get_morale_100(p)) + d))
    except Exception:
        pass
    archive[str(sy)] = dict(season=sy,teams=teams,lines=lines,bracket=bracket,champion=champ,awards=awards,leaders=leaders)
    lg["farm_veterans"] = sorted(prior | {p["player_id"] for p in rows if p["gp"]>=25})
    if hasattr(s, "pending_ui_popups"):
        from services.franchise_sim import _append_showcase_popup
        _append_showcase_popup(s, f"ahl-honours-{sy}",dict(kind="league_notice",title="AHL awards and Calder Cup",
            season_label=hall._season_label(sy),message=" · ".join(a["title"]+" — "+a["name"] for a in awards
            if a["title"] in ("Les Cunningham Award","Calder Cup","Jack A. Butterfield Trophy") or a["team_id"]==str(s.user_team_id))))
    for a in awards:
        hall._record_event(lg,"farm_award",sy,(sy,a["title"],a.get("player_id")),team_ids=[a["team_id"]],
                           player_ids=[a.get("player_id")],payload={"headline":a["name"]+" · "+a["title"]})

