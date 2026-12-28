import React, { useEffect, useState } from "react";
import PlayerHeadshot from "../PlayerHeadshot";
import { ensurePlayerHeadshotFields } from "../../utils/playerHeadshots";
import { TeamLogoMark } from "../../screens/statsCentral/cells";

/* GM Office, "All-Star weekend": push a man for the vote, choose his events, watch the night, bid to host (backend: services/allstar.py). */

const LEVELS = [["small", "Small"], ["good", "Good"], ["huge", "Huge"]];
const Face = ({ p }) => <span className="fd-face"><PlayerHeadshot player={ensurePlayerHeadshotFields({ player_id: p.id, name: p.name, position: p.pos, age: p.age, ...(p.face || {}) })} size="sm" /></span>;
const Logo = ({ t }) => <TeamLogoMark team={{ team_id: t.team || t.id, id: t.team || t.id, abbreviation: t.abbr, abbr: t.abbr, name: t.name }} size="table" />;
const last = (n) => n.split(" ").slice(1).join(" ") || n;
const many = (n, w) => `${n} ${w}${n === 1 ? "" : "s"}`;
const line = (p) => (p.goalie ? many(p.line.w, "win") : `${many(p.line.g, "goal")}, ${many(p.line.pts, "point")}`);
const val = (e, v) => (e.unit === "s" ? `${v.toFixed(e.name === "Fastest skater" ? 3 : 2)} s` : e.unit === "mph" ? `${v.toFixed(1)} mph` : `${v} ${v === 1 ? e.unit.replace(/s$/, "") : e.unit}`);

function Vote({ d, send }) {
  return (
    <section className="agt-one">
      <h2>Who should the fans vote for?</h2>
      <p>Push one man. It lifts his votes by a third. The teams are named in {d.days} {d.days === 1 ? "day" : "days"}.</p>
      <ul className="ast-vote">{d.cands.map((p) => (
        <li key={p.id} className={p.push ? "is-on" : ""}>
          <Face p={p} />
          <span><b>{p.name}</b>{line(p)}</span>
          <strong className={p.in ? "is-in" : ""}>{p.in ? "In today" : p.ahead === 1 ? "Next in line" : `${p.ahead} ahead of him`}</strong>
          <button type="button" className={`gmo-btn${p.push ? " gmo-btn--go" : ""}`} aria-pressed={p.push} onClick={() => send({ do: "push", player_id: p.id })}>{p.push ? "You push him" : "Push him"}</button>
        </li>))}
      </ul>
    </section>
  );
}

function Mine({ d, send }) {
  if (!d.mine.length) return null;
  const say = (p) => (p.wish === "go" ? "His first time. He really wants to go." : p.wish === "rest" ? "He has been often. He would like the rest." : p.times ? `He has been ${p.times === 1 ? "once" : `${p.times} times`} before.` : "");
  const flip = (p, k) => { const on = p.events.includes(k); send({ do: "events", player_id: p.id, events: on ? p.events.filter((x) => x !== k) : [...p.events, k].slice(-2) }); };
  return (
    <section className="agt-one">
      <h2>Your All-Stars</h2>
      <p>Two events each. The number is his place among the {d.men} skaters who are going. A man who rests comes back fresh, but your fans miss him.</p>
      <div className="ast-mine">{d.mine.map((p) => (
        <article key={p.id} className={p.rest ? "is-rest" : ""}>
          <header><Face p={p} /><span><b>{p.name}</b>{line(p)}. {say(p)}</span></header>
          {p.goalie ? <p>He plays goal in the breakaway event and the 3-on-3.</p> : (
            <div className="ast-pick">{Object.entries(d.events).map(([k, e]) => (
              <button key={k} type="button" disabled={p.rest} aria-pressed={p.events.includes(k)} className={p.events.includes(k) ? "is-on" : ""} onClick={() => flip(p, k)}><b>{e.name}</b><em>{d.men - p.fit[k] + 1}</em></button>))}
            </div>)}
          <button type="button" className="gmo-btn" onClick={() => send({ do: "rest", player_id: p.id, rest: !p.rest })}>{p.rest ? "Send him after all" : "Rest him"}</button>
        </article>))}
      </div>
    </section>
  );
}

function Teams({ teams, champ }) {
  return (
    <section className="agt-one">
      <h2>The four teams</h2>
      <div className="ast-teams">{Object.entries(teams).map(([n, men]) => (
        <div key={n}><h3>{n}{champ === n ? " ★" : ""}</h3><ul>{men.map((m) => <li key={m.name + m.abbr} className={m.mine ? "is-mine" : ""}><b>{m.name}</b><span>{m.pos}</span><span>{m.abbr}</span></li>)}</ul></div>))}
      </div>
    </section>
  );
}

/** Six men, one event: the bars run, then the numbers stand. */
function Race({ e, ev, live }) {
  const [go, setGo] = useState(!live);
  useEffect(() => { if (!live) return undefined; const t = setTimeout(() => setGo(true), 350); return () => clearTimeout(t); }, [live]);
  const vals = e.rows.map((r) => r.val);
  const best = e.rows[0].val;
  const worst = vals[vals.length - 1];
  const part = (v) => (best === worst ? 1 : 1 - (Math.abs(v - best) / Math.abs(worst - best)) * 0.45);
  // While it runs nobody knows who wins: the men stand in name order.
  const [done, setDone] = useState(!live);
  useEffect(() => { if (!live) return undefined; const t = setTimeout(() => setDone(true), 3100); return () => clearTimeout(t); }, [live]);
  const rows = done ? e.rows : [...e.rows].sort((a, b) => a.name.localeCompare(b.name));
  return (
    <ol className="ast-race">{rows.map((r, i) => (
      <li key={r.id} className={`${r.mine ? "is-mine" : ""}${done && i === 0 ? " is-win" : ""}`}>
        <Face p={r} />
        <span className="ast-bar"><i style={{ width: go ? `${part(r.val) * 100}%` : "0%", transitionDuration: live ? "2.6s" : "0s" }} /><b>{r.name}</b></span>
        <em>{r.abbr}</em>
        <strong>{done ? val(ev, r.val) : "…"}</strong>
      </li>))}
    </ol>
  );
}

function Game({ g }) {
  const side = (t, n, o) => (
    <div className={n > o ? "is-win" : ""}><h3>{t}</h3><strong>{n}</strong><p>{(g.goals[t] || []).map((x) => (x.n > 1 ? `${last(x.name)} ${x.n}` : last(x.name))).join(", ")}</p></div>);
  return <div className="ast-game">{side(g.a, g.x, g.y)}<span>{g.so ? "Shootout" : "Final"}</span>{side(g.b, g.y, g.x)}</div>;
}

function Night({ d, send }) {
  const N = d.night;
  const steps = [...N.events.map((e) => ({ t: d.events[e.key].name, e })), ...N.games.map((g, i) => ({ t: g.final ? "The final" : `Semi-final ${i + 1}`, g }))];
  const [at, setAt] = useState(d.seen ? -1 : 0);
  const [live, setLive] = useState(!d.seen);
  if (at < 0) {
    return (
      <>
        <section className="agt-one ast-end">
          <div><small>Skills champion</small><h2>{N.king?.name}</h2><p>{N.king?.pts} points over the night</p></div>
          <div><small>3-on-3 winners</small><h2>{N.champ}</h2><p>{N.mvp?.name} was the best player</p></div>
        </section>
        <section className="agt-one">
          <div className="ast-head"><h2>Skills night</h2><button type="button" className="gmo-btn" onClick={() => { setLive(true); setAt(0); }}>Watch it again</button></div>
          <ul className="ast-wins">{steps.map((s, i) => (
            <li key={s.t}><button type="button" onClick={() => { setLive(false); setAt(i); }}><small>{s.t}</small>{s.e ? <><b>{s.e.rows[0].name}</b><strong>{val(d.events[s.e.key], s.e.rows[0].val)}</strong></> : <><b>{s.g.x > s.g.y ? s.g.a : s.g.b}</b><strong>{Math.max(s.g.x, s.g.y)} – {Math.min(s.g.x, s.g.y)}</strong></>}</button></li>))}
          </ul>
        </section>
      </>
    );
  }
  const s = steps[at];
  const next = () => { if (at === steps.length - 1) { if (!d.seen) send({ do: "seen" }); setAt(-1); } else setAt(at + 1); };
  return (
    <section className="agt-one ast-show">
      <header>
        <div><small>{at + 1} of {steps.length}</small><h2>{s.t}</h2><p>{s.e ? d.events[s.e.key].text : "Three against three"}</p></div>
        <div className="opl-row"><button type="button" className="gmo-btn" onClick={() => { if (!d.seen) send({ do: "seen" }); setAt(-1); }}>Results</button><button type="button" className="gmo-btn gmo-btn--go" onClick={next}>{at === steps.length - 1 ? "Finish" : "Next"}</button></div>
      </header>
      {s.e ? <Race key={at} e={s.e} ev={d.events[s.e.key]} live={live} /> : <Game key={at} g={s.g} />}
      {s.e?.record && !live ? <p>A new record in this save.</p> : null}
    </section>
  );
}

function Host({ h, send }) {
  if (!h.you) return null;
  if (!h.open) return h.host ? <section className="agt-one ast-host"><Logo t={h.host} /><div><h2>{h.year} weekend: {h.host.name}</h2><p>The league has chosen the next host.</p></div></section> : null;
  const rows = [h.you, ...h.rivals];
  return (
    <section className="agt-one">
      <h2>Bring the {h.year} weekend to your city</h2>
      <p>The league decides in {h.days} {h.days === 1 ? "day" : "days"}. You pay only if you win. The weekend then earns ${h.income}M, lifts your fans, and free agents remember it that summer.</p>
      <div className="ast-bids">{LEVELS.map(([k, n]) => (
        <button key={k} type="button" aria-pressed={h.bid === k} className={h.bid === k ? "is-on" : ""} disabled={h.fund < h.costs[k]} onClick={() => send({ do: "bid", level: h.bid === k ? "" : k })}><b>{n} offer</b><strong>${h.costs[k]}M</strong><small>{h.bid === k ? "Your offer. Press to take it back" : h.fund < h.costs[k] ? "Not enough in the fund" : "Offer this"}</small></button>))}
      </div>
      <p>Building fund: <b>${h.fund}M</b>. A bigger offer helps, and so do happy fans and good facilities. Their offers are secret.</p>
      <ul className="ast-rivals">{rows.map((r, i) => (
        <li key={r.id} className={i ? "" : "is-mine"}><Logo t={r} /><b>{i ? r.name : "You"}</b><span>Fans <strong>{r.fans}</strong></span><span>Facilities <strong>{r.rooms}</strong> of 5</span></li>))}
      </ul>
    </section>
  );
}

export default function AllStarDesk({ data, act, reload }) {
  const d = data.allstar;
  const send = async (body) => { const r = await act({ action: "allstar", ...body }, { silent: body.do === "seen" || body.do === "events" }); if (r?.ok) reload(); };
  const top = {
    none: ["No All-Star weekend this season", d.why], missed: ["The weekend is over", d.why],
    vote: ["The vote is on", "Eleven men from each division go. Every club sends at least one."],
    named: [`${d.days} ${d.days === 1 ? "day" : "days"} to the weekend`, d.mine?.length ? d.mine.length === 1 ? "You have one All-Star. Set up his night." : `You have ${d.mine.length} All-Stars. Set up their night.` : "The teams are named."],
    over: d.seen ? [`All-Star weekend ${d.year}`, "Everything that happened."] : ["The lights are on", "Six events, then the 3-on-3."],
  }[d.step];
  const best = Object.entries(d.best);
  return (
    <div className="agt ast">
      <section className="agt-ask ast-top"><div><h2>{top[0]}</h2><p>{top[1]}</p></div>{d.host?.id ? <div className="ast-city"><Logo t={d.host} /><span>Hosts<b>{d.host.name}</b></span></div> : null}</section>
      {d.step === "vote" ? <Vote d={d} send={send} /> : null}
      {d.step === "named" ? <Mine d={d} send={send} /> : null}
      {d.step === "over" ? <Night d={d} send={send} /> : null}
      {d.teams && (d.step === "named" || d.seen) ? <Teams teams={d.teams} champ={d.night?.champ} /> : null}
      {d.step !== "over" || d.seen ? <Host h={d.hosting} send={send} /> : null}
      {d.seen || d.step !== "over" ? (d.past.length ? (
        <section className="agt-one"><h2>Weekends so far</h2><ul className="ast-past">{d.past.map((p) => <li key={p.season}><b>{p.season + 1}</b><span>{p.champ} won</span><span>Skills: {p.king}</span></li>)}</ul>
          {best.length ? <><h3>Records in this save</h3><ul className="ast-past">{best.map(([k, b]) => <li key={k}><b>{d.events[k].name}</b><span>{b.name}, {b.season + 1}</span><span>{val(d.events[k], b.val)}</span></li>)}</ul></> : null}</section>) : null) : null}
    </div>
  );
}
