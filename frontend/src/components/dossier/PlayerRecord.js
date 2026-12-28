import React, { useState } from "react";
import "./PlayerRecord.css";

const clock = s => s == null ? "—" : Math.floor(s/60) + ":" + String(s%60).padStart(2,"0");
const ratio = (a,b,scale=1) => b ? (a*scale/b).toFixed(2) : "—";
const label = s => String(s || "").replace(/_/g," ");

export function UnitReadout({role, kind, draft}) {
  if (!role) return null;
  const code = kind.toUpperCase();
  const assigned = draft ?? role.unit;
  return <article className="unit-readout">
    <strong>{code} satisfaction · {role.satisfaction}/100</strong>
    <div>{role.expected ? "Wants "+code+role.expected : "No unit expected"} · {draft != null ? "Draft" : "Saved"} {assigned ? code+assigned : role.saved || draft != null ? "off unit" : "unknown"}</div>
    <div>{role.avg == null ? "Awaiting game minutes" : clock(role.avg)+" per game with opportunities · last "+role.seconds.length}</div>
    <small>{role.reason}</small>
    {role.shortfall > 0 && <div className="unit-warning">Usage deficit · {role.shortfall}{role.pressure ? " · Trade and extension concerns" : ""}</div>}
  </article>;
}

export function deeperStats(games, goalie) {
  const sum = key => games.reduce((n,g)=>n+Number(g[key] || 0),0);
  const count = fn => games.filter(fn).length;
  const n = games.length, toi = sum("toi_sec"), pp = sum("pp_toi_sec"), pk = sum("pk_toi_sec");
  const recent = games.slice(-5);
  const split = rows => {
    const total = key => rows.reduce((v,g)=>v+Number(g[key] || 0),0);
    return goalie ? ratio(total("sv"),total("sa")) : ratio(total("pts"),rows.length);
  };
  const metric = goalie ? " SV rate" : " P/GP";
  const common = [
    ["Home"+metric,split(games.filter(g=>g.home))],["Road"+metric,split(games.filter(g=>!g.home))],
    ["Wins"+metric,split(games.filter(g=>g.team_result==="W"))],["Losses"+metric,split(games.filter(g=>g.team_result!=="W"))],
    ["Last 5"+metric,split(recent)],["Prior 5"+metric,split(games.slice(-10,-5))],
    ["First stars",count(g=>g.star===1)],["Highest TOI",clock(Math.max(...games.map(g=>g.toi_sec)))],
  ];
  return common.concat(goalie ? [
    ["Shots faced / 60",ratio(sum("sa"),toi,3600)],["Saves / 60",ratio(sum("sv"),toi,3600)],
    ["30+ shot games",count(g=>g.sa>=30)],["40+ shot games",count(g=>g.sa>=40)],
    ["High volume SV rate",split(games.filter(g=>g.sa>=30))],["Peak saves",Math.max(...games.map(g=>g.sv||0))],
    ["One GA or fewer",count(g=>g.ga<=1)],["Four GA or more",count(g=>g.ga>=4)],
    ["No decisions",count(g=>g.decision==="ND")],["Saves / game",ratio(sum("sv"),n)]
  ] : [
    ["Even strength P/60",ratio(sum("pts")-sum("ppg")-sum("ppa")-sum("shg")-sum("sha"),toi-pp-pk,3600)],
    ["PP points / 60",ratio(sum("ppg")+sum("ppa"),pp,3600)],["SH points / 60",ratio(sum("shg")+sum("sha"),pk,3600)],
    ["PP share (%)",ratio(pp,toi,100)],["PK share (%)",ratio(pk,toi,100)],
    ["Goals / 60",ratio(sum("g"),toi,3600)],["Assists / 60",ratio(sum("a"),toi,3600)],
    ["Shots / 60",ratio(sum("sog"),toi,3600)],["Individual xG / 60",ratio(sum("ixg"),toi,3600)],
    ["Hits / 60",ratio(sum("hit"),toi,3600)],["Blocks / 60",ratio(sum("blk"),toi,3600)],
    ["PIM / 60",ratio(sum("pim"),toi,3600)],["Takeaways − giveaways",sum("tk")-sum("gv")],
    ["Point games (%)",ratio(count(g=>g.pts>0),n,100)],["Multi-goal games",count(g=>g.g>=2)],
    ["Shotless games",count(g=>!g.sog)],["Peak points",Math.max(...games.map(g=>g.pts||0))],
  ]);
}

function RecordTable({cols,rows}) {
  return <div className="pr-scroll"><table><thead><tr>{cols.map(c=><th key={c}>{c}</th>)}</tr></thead>
    <tbody>{rows.map((row,i)=><tr key={i}>{row.map((v,j)=><td key={j}>{v ?? "—"}</td>)}</tr>)}</tbody></table></div>;
}

export default function PlayerRecord({log}) {
  const [scope,setScope] = useState("regular_season");
  const [club,setClub] = useState("");
  const record = log?.record;
  if (!record) return null;
  const {special_teams:roles, trade_history:trades, roster_history:moves, morale_history:history, team_splits:splits} = record;
  const games = log.games.filter(g=>g.toi_sec>0);
  const scopes = [...new Set(games.map(g=>g.scope || "regular_season"))];
  const current = scopes.includes(scope) ? scope : scopes[0];
  const period = games.filter(g=>(g.scope || "regular_season")===current);
  const clubs = new Map(period.map(g=>[g.team_id,g.team_name]));
  const sample = clubs.has(club) ? period.filter(g=>g.team_id===club) : period;
  const goalie = log.is_goalie;
  return <div className="player-record">
    {roles?.pp && <><h4>Special teams</h4><small>Quick simulations estimate minutes from deployment and opportunities. Satisfaction starts at 60. Usage deficit rises with missed opportunities and falls with meaningful shifts.</small><div className="pr-units">
      {["pp","pk"].map(k=><UnitReadout key={k} role={roles[k]} kind={k}/>)}
    </div></>}
    <details open={splits.length>1}><summary>NHL team splits · {splits.length}</summary>
      {splits.length ? <RecordTable cols={["Season","Club","Stage","GP",...(goalie?["W","L","OTL","SV rate","GAA","SO"]:["G","A","PTS","+/-","PP pts","SH pts","TOI/G"]),"First game","Last game"]}
        rows={splits.map(s=>[s.year,s.team,label(s.scope),s.gp,...(goalie?[s.w,s.l,s.otl,s.sv_pct,s.gaa,s.so]:[s.g,s.a,s.pts,s.pm,s.ppp,s.shp,clock(s.toi_per_gp)]),s.first,s.last])}/>
        : <p>No stored NHL appearances.</p>}
      <small>From saved box scores. Seasons with missing boxes may have partial totals.</small>
    </details>
    {sample.length>0 && <details><summary>Deeper analytics · {log.season_label} · {sample.length} GP</summary>
      <select aria-label="Game stage" value={current} onChange={e=>{setScope(e.target.value);setClub("");}}>
        {scopes.map(s=><option key={s} value={s}>{label(s)}</option>)}</select>
      <select aria-label="Team split" value={club} onChange={e=>setClub(e.target.value)}><option value="">All clubs</option>
        {[...clubs].map(([id,name])=><option key={id} value={id}>{name}</option>)}</select>
      <dl>{deeperStats(sample,goalie).map(([k,v])=><div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>
    </details>}
    <details><summary>Morale history · {history.length} games</summary>
      {history.length ? <><small>PP and PK show satisfaction. The last column isolates the special-teams morale change.</small>
        <RecordTable cols={["Game","Morale","PP","PK","ST change"]} rows={[...history].reverse()}/></> : <p>History starts with newly recorded games.</p>}
    </details>
    <details><summary>Trade history · {trades.length}</summary>
      {trades.length ? trades.map((t,i)=><p key={i}><b>{t.date} · {t.from} → {t.to}</b><br/>{t.headline}</p>) : <p>No completed trades on file.</p>}
    </details>
    <details><summary>Roster history · {moves.length}</summary>
      {moves.length ? moves.map((m,i)=><p key={i}>{m.date} · {m.team} · {label(m.action)} {label(m.location)}</p>) : <p>No roster moves recorded since tracking began.</p>}
    </details>
  </div>;
}
