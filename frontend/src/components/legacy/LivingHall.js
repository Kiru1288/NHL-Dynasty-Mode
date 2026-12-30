import React, { useEffect, useState } from "react";
import { apiError, legacyApi, seasonLabel } from "./legacyApi";
import { CrestSVG } from "./crest";
import CareerStories, { CareerCard } from "./CareerStories";
import "./living.css";

export const galleries = [
  ["careers","Life stories","What made or broke them","✎"],
  ["pulse","Record watch","Chases & anniversaries","↗"],
  ["stars","All-Star weekend","NHL & AHL","★"],
  ["farm","AHL Hall","Awards & development","◆"],
  ["honour","Honour nights","Rafters & invitations","#"],
  ["ballot","Hall of Fame","Voting & inductions","♛"],
  ["museum","Museum","Dynasties & artifacts","◈"],
  ["trees","Trade trees","Assets & outcomes","⇄"],
  ["gm","GM career","Clubs & reputation","✦"],
].map(([id,label,sub,glyph])=>({id,label,sub,glyph}));

export function useHistoryPage(page,tid,pid,change) {
  const [data,set]=useState(null);
  useEffect(()=>{
    let live=true;
    set(null);
    if(page && (page!=="player" || pid)) legacyApi.living(page,tid,pid).then(d=>{if(live)set(d);})
      .catch(e=>{if(live)set({error:apiError(e)});});
    return ()=>{live=false;};
  },[page,tid,pid,change]);
  return data;
}
function Watch({items=[],open}) {
  return items.map((x,i)=><div className="lh-line" key={i}>
    {open && <button onClick={()=>open(x.player_id)}>{x.name}</button>}
    <span>{x.left} {x.stat.toUpperCase()} to {x.label} · {x.value} / {x.target}
      {x.holder && <small>Held by {x.holder} · {x.target-1}</small>}</span>
    <progress value={x.value} max={x.target}/>
  </div>);
}
export function Honors({pid,compact=false,ballot=true}) {
  const d=useHistoryPage("player",undefined,pid);
  if (!d || d.error) return compact?null:<p>{d?.error || "Loading honours…"}</p>;
  if(!Array.isArray(d.honors) || !Array.isArray(d.watch) || !d.projection) return compact?null:<p>No honours available.</p>;
  if(compact && !d.honors.length && !d.watch.length && !d.rank) return null;
  return <>{d.story && !compact && <CareerCard row={d.story}/>}<section className="living living-honors">
    <h3>{d.hof?"Hall of Fame · "+seasonLabel(d.hof.inducted_season):"Career honours"}
      {d.rank? " · "+d.team+" #"+d.rank+" in archived "+d.stat.toUpperCase():""}</h3>
    {ballot && !compact && !d.hof && <p>Projected ballot chance · {d.projection.probability}% from archived seasons
      {d.projection.eligible?" · Eligible "+seasonLabel(d.projection.eligible):""}</p>}
    <Watch items={d.watch}/>
    {d.honors.slice(0,compact?4:undefined).map((a,i)=><div key={i} className="lh-line"><b>{seasonLabel(a.season)}</b><span>{a.title}</span>{a.team} {a.group}</div>)}
    {!compact && !d.honors.length && <p>No honours recorded yet.</p>}
    {!compact && d.events.map((e,i)=><p key={i}>{e}</p>)}
  </section></>;
}
function Weekend({e,open}) {
  return <article><h3>{e.iso} · {e.title}</h3>
    <div className="lh-banner">{e.winner} win · MVP {e.mvp_name}</div>
    {e.skills.length>0 && <details><summary>AHL All-Star Skills Competition</summary>
      {e.skills.map(x=><p key={x.event}>{x.event} · {x.winner}</p>)}</details>}
    {e.games.map((g,i)=><div className="lh-line" key={i}><b>{g.final?"Final":"3-on-3"}</b>{g.a} {g.x} – {g.y} {g.b}</div>)}
    {Object.entries(e.teams).map(([k,v])=><details key={k}><summary>{k} · {v.length} selections</summary>
      {v.map(p=><div className="lh-line" key={p.player_id}><button onClick={()=>open(p.player_id)}>{p.name}</button>
      <span>{p.pos} · {p.team}</span>{p.exhibition_goals || 0} G</div>)}</details>)}
  </article>;
}
function Farm({d,tid,open}) {
  const [stat,set]=useState("pts");
  return <>
    <article><h3>Affiliate record book</h3>
    {Object.entries(d.numbers).map(([n,p])=><strong key={n}>#{n} · {p.name}　</strong>)}
    <select value={stat} onChange={e=>set(e.target.value)} aria-label="Rank affiliate players">
      {Object.entries({pts:"Points",g:"Goals",w:"Wins",gp:"Games",nhl_gp:"NHL games",nhl_pts:"NHL points",nhl_w:"NHL wins"}).map(([v,l])=><option key={v} value={v}>{l}</option>)}
    </select>
    {[...d.players].sort((a,b)=>b[stat]-a[stat]).slice(0,25).map((p,i)=><div className="lh-line" key={p.player_id}>
      <b>{i+1}</b><button onClick={()=>open(p.player_id)}>{p.name}</button>
      <span>AHL · {p.gp} GP / {p.pts} P / {p.w} W</span> NHL · {p.nhl_gp} GP / {p.nhl_pts} P / {p.nhl_w} W</div>)}
    <details><summary>Development rankings · 41+ NHL games since first affiliate season</summary>
      {d.development.map((r,i)=><div key={i} className="lh-line">{i+1} · {r.name} <span>{r.graduates} of {r.players}</span>{r.pct}%</div>)}</details>
    </article>
    <p>Archived after the NHL Final. The Calder Cup uses a seeded knockout bracket. Rookie eligibility uses tracked games and age. Sportsmanship uses availability and penalties.</p>
    {d.years.map(y=><article key={y.season}><h3>{seasonLabel(y.season)} · AHL awards</h3>
      {y.awards.map((a,i)=><div className="lh-line" key={i}><span>{a.title}{a.visits!=null && " · "+a.visits+" simulated community visits"}</span>
        {a.player_id?<button onClick={()=>open(a.player_id)}>{a.name}</button>:<b>{a.name}</b>}{a.player_id && a.team}</div>)}
      <details><summary>Calder Cup results</summary>{y.bracket.map((g,i)=><p key={i}>{y.teams.find(t=>t.team_id===g.away)?.name} {g.y} – {g.x} {y.teams.find(t=>t.team_id===g.home)?.name}</p>)}</details>
      <details><summary>{y.teams.find(t=>t.team_id===tid)?.name} · season roster</summary>
        {y.roster.map((p,i)=><p key={i}>{p.name} · {p.gp} GP · {p.pts} P · {p.w} W</p>)}</details>
    </article>)}
  </>;
}
function Ceremony({d,tid,user,refresh}) {
  const [kind,setKind]=useState("Retirement");
  const [msg,setMsg]=useState("");
  const [busy,setBusy]=useState(false);
  const pool=kind==="AHL retirement"?d.affiliates:d.names;
  async function submit(e){
    e.preventDefault();
    if(busy)return;
    setBusy(true);
    const b=Object.fromEntries(new FormData(e.currentTarget));
    try {await legacyApi.ceremony({...b,kind,team_id:tid});refresh();}
    catch(err){setMsg(apiError(err));}
    finally {setBusy(false);}
  }
  return <article>
    <h3>In the rafters</h3>
    <div className="lh-case">{Object.entries(d.numbers).map(([n,p])=><strong key={n}>#{n}<small>{p.name}</small></strong>)}</div>
    {user && <form onSubmit={submit}>
      <h3>Book a home game</h3>
      <select value={kind} onChange={e=>setKind(e.target.value)} aria-label="Honour">
        {["Retirement","Ring of Honour","AHL retirement"].map(x=><option key={x}>{x}</option>)}</select>
      <select required name="player_id" aria-label="Honouree" key={kind}><option value="">Select a player</option>
        {Object.entries(pool).sort((a,b)=>String(a[1]).localeCompare(b[1])).map(([id,n])=><option key={id} value={id}>{n || id}</option>)}</select>
      {kind!=="Ring of Honour" && <input required name="number" type="number" placeholder="No." min="0" max="99" aria-label="Number"/>}
      <select name="iso" required aria-label="Home date"><option value="">Select home date</option>{d.dates.map(x=><option key={x}>{x}</option>)}</select>
      {kind!=="AHL retirement" && <label><input name="invite" type="checkbox" defaultChecked/> Invite former teammates and captains</label>}
      <p>{!Object.keys(pool).length?"Complete a season to unlock alumni. ":null}Retired numbers are reserved immediately. Ring honours leave numbers available.</p>
      <button disabled={busy || !d.dates.length || !Object.keys(pool).length}>Schedule ceremony</button>{msg && <p role="alert">{msg}</p>}
    </form>}
    {d.ceremonies.map((x,i)=><details key={i}><summary>{x.iso} · {x.kind} · {x.name} {x.held?"✓":""}</summary>
      <p>{x.number!=null && "#"+x.number+" · "}{x.guests?.join(", ") || "Club celebration"}</p></details>)}
  </article>;
}
function Tree({nodes,open}) {
  return <ul>{nodes.map((n,i)=><li key={i}>{n.player_id?<button onClick={()=>open(n.player_id)}>{n.label}</button>:n.label}
    <small>{n.gp} GP · {n.pts} P · {n.w} W · {n.cups} Cups · {n.value} value</small>
    {n.next && <b>{n.next}</b>}{!!n.children.length && <Tree nodes={n.children} open={open}/>}</li>)}</ul>;
}
function Museum({d,open,team}) {
  return <><article><h3>Colours through the years</h3><div className="lh-case">{d.looks.map(x=>{
    const id=x.identity || {};
    return <strong key={x.version}>{id.crest && <CrestSVG crest={id.crest} size={72}/>}<small>{x.effective_season} · {id.name}</small>
      {Object.values(id.uniforms || {}).filter(Boolean).slice(0,3).map((u,i)=><svg key={i} viewBox="0 0 48 42" width="46">
        <path fill={u.body || id.colors?.primary || "#244269"} stroke="#ffdf80" d="M14 3L3 10 1 26 10 29 13 20 13 39H35V20L38 29 47 26 45 10 34 3 29 3Q24 14 19 3Z"/>
        <path stroke={u.stripe_color || id.colors?.secondary || "#fff"} strokeWidth="3" d="M13 32H35"/></svg>)}</strong>;
  })}</div>
    <details><summary>Captains wall</summary>{d.captains.filter(c=>c.role==="C").map((c,i)=><p key={i}>{c.name} · {c.start_season} – {c.end_season || "present"}</p>)}</details>
    <details><summary>Individual trophies · {d.trophies.length}</summary>{d.trophies.map((a,i)=><p key={i}>{a.award} · {a.player_name}</p>)}</details>
    <details><summary>Game pucks · {d.pucks.length}</summary>{d.pucks.map(x=><p key={x.id}>● {x.iso} · {x.payload.headline || x.payload.name}</p>)}</details>
  </article>
  {d.eras.map(y=><article key={y.season}><h3>{seasonLabel(y.season)} · {y.tags.join(" · ") || "Playoff run"}</h3>
    {y.champion && <div className="lh-banner">🏆 Stanley Cup · ◉ Championship ring</div>}<p>{y.story}</p>
    <details><summary>Legacy starting six & roster</summary>
    {["G","D","F"].flatMap(pos=>y.roster.filter(r=>(r.pos==="G"?"G":r.pos?.includes("D")?"D":"F")===pos).slice(0,{G:1,D:2,F:3}[pos])).map(p=><button key={p.player_id} onClick={()=>open(p.player_id)}>{p.pos} · {p.name}</button>)}
    {y.roster.map((p,i)=><p key={i}>{p.name} · {p.gp} GP · {p.pts} P · {p.w} W</p>)}</details>
    <details><summary>Greatest games · playoffs</summary>{[...y.games].sort((a,b)=>b.ot_periods-a.ot_periods || b.game-a.game).map((g,i)=><p key={i}>Game {g.game} · {team(g.away_id)} {g.away_score} – {g.home_score} {team(g.home_id)} {g.ot_periods>0 && "OT"}</p>)}</details></article>)}</>;
}

export function Gallery({page,tid,open,team,user}) {
  const [rev,setRev]=useState(0);
  const d=useHistoryPage(page,tid,undefined,rev);
  if(!d || d.error)return <div className="lgh-panel">{d?.error || "Loading history…"}</div>;
  if(page==="careers") return <CareerStories key={tid} d={d} open={open}/>;
  return <div className="living">
    {page==="stars" && (d.events.length?d.events.map(e=><Weekend key={e.iso} e={e} open={open}/>):<p>First weekend in February · NHL exhibitions skip Olympic and 4 Nations seasons. The AHL Classic runs each February.</p>)}
    {page==="farm" && <Farm d={d} tid={tid} open={open}/>}
    {page==="honour" && <Ceremony d={d} tid={tid} user={user} refresh={()=>setRev(v=>v+1)}/>}
    {page==="museum" && <Museum d={d} open={open} team={team}/>}
    {page==="trees" && <><p>Post-trade production by season · 0.1 per game, 1 per point, 2 per win and 50 per Cup. Picks without a confirmed owner stay unresolved.</p>
      {!d.trades.length && <p>Trades appear after season archiving.</p>}
      {d.trades.map((t,i)=><details key={i}><summary>{t.grade} · {t.date} · {t.title} · {t.delta>0?"+":""}{t.delta}</summary>
        {t.sides.map((s,j)=><div key={j}><h3>{team(s.team_id)} · {s.value} {j===0 && t.delta!==0 && " · Leading"}</h3><Tree nodes={s.nodes} open={open}/></div>)}</details>)}</>}
    {page==="pulse" && <><article><h3>Within ten · club & league</h3>
      {!d.watch.length && <p>Record chases will appear as players approach a milestone.</p>}
      <Watch items={[...d.watch].sort((a,b)=>Number(b.team_id===tid)-Number(a.team_id===tid))} open={open}/></article>
      <article><h3>On this day</h3>{d.today.length?d.today.map(e=><p key={e.id}>{e.iso} · {e.payload.headline || e.type}</p>):"No anniversary today."}
      <h3>Recent history</h3>{d.latest.map(e=><p key={e.id}>{e.iso || seasonLabel(e.season)} · {e.payload.headline}</p>)}</article></>}
    {page==="ballot" && <><article><h3>Induction hall</h3><p>Three years after retirement · 15 of 20 votes · up to six inductees per class. Builders become eligible after ten seasons.</p>
      {d.inductees.map((r,i)=><div className="lh-line" key={i}><b>{seasonLabel(r.inducted_season)}</b>{r.role?r.role+" · "+r.name:<button onClick={()=>open(r.player_id)}>{r.name}</button>}
        <span>{r.first_ballot && "First ballot · "}{r.reasons?.join(" · ")}</span></div>)}</article>
      {Object.entries(d.votes).reverse().map(([y,list])=><details key={y}><summary>{seasonLabel(Number(y))} · Voting results</summary>{list.map(r=><p key={r.player_id}>{r.name} · {r.votes}/20 {r.inducted?"★":""}</p>)}</details>)}
      <details><summary>Candidate projections · {d.waiting.length}</summary>{[...d.waiting].sort((a,b)=>b.score-a.score).map(x=><p key={x.player_id}>{x.name} · {x.probability}% · eligible {seasonLabel(x.eligible)}</p>)}</details></>}
    {page==="gm" && <><article><h3>Your front office</h3>
      <p>{d.regulars} of {d.picks} picks reached 200 games · {d.stars.length} stars with 500 points or 200 wins</p>
      {d.stars.map(p=><button key={p.player_id} onClick={()=>open(p.player_id)}>{p.name}</button>)}
      {d.best && <p>Best trade · {d.best.title} ({d.best.delta})<br/>Worst trade · {d.worst.title} ({d.worst.delta})</p>}
      {d.years.map((x,i)=><div className="lh-line" key={i}><b>{x.season} · {x.team}</b><span>#{x.rank} · {x.w}-{x.l}-{x.otl} · ${x.payroll}M {x.payroll_efficiency && " · "+x.payroll_efficiency+" points per $1M"} {x.improvement!=null && " · Rank change "+(x.improvement>0?"+":"")+x.improvement}</span>{x.coach} {i>0 && x.coach!==d.years[i-1].coach && " replaces "+d.years[i-1].coach}</div>)}</article>
      <article><h3>Historical standings</h3>{!d.rows.length && <p>Career results begin at season rollover.</p>}{d.rows.map((x,i)=><div key={i} className="lh-line"><b>{i+1} · {x.name}</b><span>{x.clubs.join(" / ")} · {x.w}-{x.l}-{x.otl}</span>{x.cups} Cups · {x.seasons}/10 seasons</div>)}</article></>}
  </div>;
}
