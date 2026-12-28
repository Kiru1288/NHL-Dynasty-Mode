import React, { useEffect, useRef, useState } from "react";
import PlayerHeadshot from "../components/PlayerHeadshot";
import { requestNtcWaive } from "../services/franchiseService";
import "./TradeClauseMeeting.css";

export function protectionOf(p) {
  if (!p || p.type === "pick" || p.type === "prospect" || p.isDraftRights) return "";
  const clause = [p.protection, p.clauseLabel].join(" ").toUpperCase();
  if (/NMC|NO.MOVEMENT/.test(clause)) return "NMC";
  if (/M-?NTC|MODIFIED/.test(clause)) return "M-NTC";
  return /NTC|NO.TRADE/.test(clause) || p.requiresNtcWaive ? "NTC" : "";
}

function message(err) {
  const detail = err.response?.data?.detail;
  return (typeof detail === "string" ? detail : detail?.message) || "Could not reach the player. Check the trade and try again.";
}

export function useTradeMeetings(left, right, userId, partnerId, date, routes) {
  const [decisions, setDecisions] = useState({});
  const [openKey, open] = useState("");
  const [retry, setRetry] = useState(0);
  const moves = [];
  const groups = Array.isArray(routes) && routes.length
    ? routes
    : (userId && partnerId ? [[left, userId, partnerId], [right, partnerId, userId]] : []);
  for (const group of groups) {
    const assets = group.assets || group[0] || [];
    const from = group.from || group[1];
    const fallbackTo = group.to || group[2];
    for (const player of assets) {
      const label = protectionOf(player);
      if (!label) continue;
      const to = player?.destTeamId || fallbackTo;
      if (!from || !to || String(from) === String(to)) continue;
      const payload = {player_id:String(player.id),source_team_id:String(from),destination_team_id:String(to)};
      const key = JSON.stringify([date, label, payload]);
      moves.push({player, label, key, payload, decision:decisions[key]});
    }
  }
  const signature = JSON.stringify(moves.map(({key,payload})=>[key,payload]));
  useEffect(()=>{
    let active = true;
    const requests = JSON.parse(signature);
    setDecisions({});
    for (const [key,payload] of requests) {
      const put = d => { if (active) setDecisions(prev=>({...prev,[key]:{...d,payload}})); };
      requestNtcWaive({...payload,preview:true}).then(r=>put(r.decision)).catch(e=>put({error:message(e)}));
    }
    return ()=>{active=false;};
  },[signature,retry]);
  const pending = moves.filter(m=>!m.decision?.accepted);
  const current = moves.find(m=>m.key===openKey);
  return {decisions, moves, pending, current, open, retry:()=>setRetry(n=>n+1),
    resolve:(key,decision)=>setDecisions(prev=>({...prev,[key]:{...decision,payload:current.payload}}))};
}

function Package({team,assets}) {
  return <section><h4>{team.name} sends</h4>
    {assets.map(p=><div key={p.type+"-"+p.id}>{p.name || p.label || (p.year+" · Round "+p.round)}
      {p.retained_pct>0 && <small> · {p.retained_pct<=1? Math.round(p.retained_pct*100):p.retained_pct}% retained</small>}</div>)}
  </section>;
}

export default function TradeClauseMeeting({meeting,userTeam,partnerTeam,left,right,teamsById}) {
  const {current:m,pending}=meeting;
  const own = String(userTeam.id)===m.payload.source_team_id;
  const destId = String(m.payload.destination_team_id || "");
  const destination = (teamsById && teamsById[destId]) || (own ? partnerTeam : userTeam);
  const [busy,setBusy]=useState(false);
  const [error,setError]=useState("");
  const lock=useRef(false);
  const dialog=useRef(null);
  const d=m.decision;
  const next=pending.find(x=>x.key!==m.key);
  const close=()=>{if(!lock.current)meeting.open("");};
  useEffect(()=>{
    const node=dialog.current;
    node.showModal();
    return ()=>node.close();
  },[]);
  async function ask(){
    if(lock.current || !d?.can_request || d.accepted)return;
    lock.current=true;
    setBusy(true);
    setError("");
    try {
      const result=await requestNtcWaive(m.payload);
      if(!result.decision)throw new Error();
      meeting.resolve(m.key,{...result.decision,can_request:false});
    } catch(e) {setError(message(e));}
    finally {lock.current=false;setBusy(false);}
  }
  return <dialog className="clause-room" ref={dialog} aria-labelledby="clause-title"
    onCancel={e=>{e.preventDefault();close();}} onKeyDown={e=>e.stopPropagation()}>
    <header><PlayerHeadshot player={m.player} size="lg" showFlag={false}/>
      <div><small>Meetings · {own?"Private office":"Through the other GM"} · {m.label}</small>
      <h2 id="clause-title">{m.player.name}</h2><b>Proposed destination · {destination.name}</b></div></header>
    <div className="clause-deal"><Package team={userTeam} assets={left}/><Package team={partnerTeam} assets={right}/></div>
    <div role="status">
      {!d ? "Checking this destination…" : d.error ? d.error : d.accepted ?
        <><strong>{d.waived===false?"Destination approved":"Consent granted"}</strong>
          <p>{d.reason}</p>{(d.expires_label || d.consent?.expires_label) && <p>Valid through {d.expires_label || d.consent.expires_label}.</p>}
          <p>{pending.length ? pending.length+" more decision(s) needed." : "Return to the desk to review the deal before proposing."}</p></> :
        d.can_request ? <><p>{own?"“We’re discussing a trade with "+destination.name+". Would you waive your "+m.label+" for this move?”":
        "Ask "+(partnerTeam?.name || "the other GM")+" to speak with "+m.player.name+" about waiving for "+destination.name+"."}</p>
        <p>This request can affect trust. If the player declines, you'll need to wait before asking again. The trade stays in draft.</p></> :
        <><strong>Consent declined</strong><p>{d.reason}</p>{d.reask_after_label && <p>Ask again after {d.reask_after_label}.</p>}</>}
    </div>
    {error && <p role="alert">{error}</p>}
    <footer><button disabled={busy} onClick={close}>Back to trade</button>
      {d?.error || error ? <button onClick={()=>{setError("");meeting.retry();}}>Check status</button> :
        d?.can_request && !d.accepted ? <button disabled={busy} onClick={ask}>{busy?"Waiting…":own?"Ask to waive":"Request permission via GM"}</button> :
        next && d && <button onClick={()=>meeting.open(next.key)}>Meet next player</button>}
    </footer>
  </dialog>;
}
