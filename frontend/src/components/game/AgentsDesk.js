import React, { useRef, useState } from "react";

/* GM Office, "Agents": five people who represent every player, and what each of them thinks of you. */

const up = (w) => w[0].toUpperCase() + w.slice(1);
const tone = (v) => (v >= 68 ? "good" : v >= 45 ? "even" : "bad");

function Ask({ a, days, send }) {
  return (
    <section className="agt-ask">
      <div>
        <small>{a.agent_name} asks for a favour</small>
        <h2>{a.need}</h2>
        <p>{a.text} Overall {a.ovr}.</p>
      </div>
      <div>
        <button type="button" className="gmo-btn gmo-btn--go" onClick={() => send({ do: "promise" })}>Promise it</button>
        <button type="button" className="gmo-btn" onClick={() => send({ do: "refuse" })}>Say no</button>
        <p>Do it in {days} days and {a.w.he} owes you one. Break your word and {a.w.he} will not forget. {up(a.w.he)} waits {a.days} more {a.days === 1 ? "day" : "days"} for your answer.</p>
      </div>
    </section>
  );
}

function Favour({ a, send }) {
  const [pid, setPid] = useState("");
  const p = a.yours.find((x) => x.id === pid);
  const people = [...a.yours, ...a.tips.filter((t) => !a.yours.some((y) => y.id === t.id))];
  return (
    <div className="agt-favour">
      <h3>{up(a.w.he)} owes you {a.owed === 1 ? "a favour" : `${a.owed} favours`}</h3>
      <label>Use it on
        <select value={pid} onChange={(e) => setPid(e.target.value)}>
          <option value="">Pick a client</option>
          {people.map((x) => <option key={x.id} value={x.id}>{x.name}, {x.ovr}{x.club ? ` (${x.club})` : ""}{x.out ? ", wants out" : ""}</option>)}
        </select>
      </label>
      <div className="job-row">
        <button type="button" className="gmo-btn gmo-btn--go" disabled={!pid} onClick={() => send({ do: "discount", agent: a.id, player_id: pid })}>He asks 10% less</button>
        {p?.out ? <button type="button" className="gmo-btn gmo-btn--go" onClick={() => send({ do: "calm", agent: a.id, player_id: pid })}>He takes back his trade demand</button> : null}
      </div>
    </div>
  );
}

export default function AgentsDesk({ data, act, reload }) {
  const d = data.agents_desk;
  const [id, setId] = useState(d.agents[0]?.id);
  const one = useRef(null);
  const pick = (x) => {
    setId(x);
    // On a phone the agent opens below the list, out of sight.
    if (window.innerWidth <= 860) setTimeout(() => one.current?.scrollIntoView({ block: "start" }), 30);
  };
  const a = d.agents.find((x) => x.id === id) || d.agents[0];
  const send = async (body) => { const r = await act({ action: "agents", ...body }); if (r?.ok) reload(); };
  return (
    <div className="agt">
      {d.ask ? <Ask a={d.ask} days={d.job_days} send={send} /> : null}
      {d.jobs.length ? (
        <section className="agt-jobs">
          <h3>You gave your word</h3>
          <ul>
            {d.jobs.map((j) => (
              <li key={j.player_id}><strong>{j.days}</strong><span><b>{j.need}</b><em>{j.days === 1 ? "day" : "days"} left. Promised to {j.agent_name}{j.played != null ? `. ${j.played} of 3 games played` : ""}</em></span></li>
            ))}
          </ul>
        </section>
      ) : null}
      {d.pairs.length ? (
        <section className="agt-jobs">
          <h3>Friends who want to sign together</h3>
          <p>Sign one and the other is much keener to follow.</p>
          <ul>
            {d.pairs.map((p) => (
              <li key={p.players[0].id}><span><b>{p.players.map((x) => `${x.name}, ${x.ovr}${x.state === "yours" ? " (signed with you)" : ""}`).join(" and ")}</b><em>{p.why}. Agent: {p.agent_name}</em></span></li>
            ))}
          </ul>
        </section>
      ) : null}

      <div className="agt-main">
        <nav className="agt-list" aria-label="Agents">
          {d.agents.map((x) => (
            <button type="button" key={x.id} aria-pressed={x.id === a.id} className={`is-${tone(x.trust)}${x.id === a.id ? " is-on" : ""}`} onClick={() => pick(x.id)}>
              <strong>{x.trust}</strong>
              <span><b>{x.name}</b><em>{x.word}</em></span>
              <small>{x.yours.length} on your club{x.owed ? <i>Owes you {x.owed}</i> : null}</small>
            </button>
          ))}
        </nav>
        <section className="agt-one" key={a.id} ref={one}>
          <header>
            <div><small>{a.agency}, {a.clients} NHL clients</small><h2>{a.name}</h2><p>{a.look}</p></div>
            <div className={`agt-trust is-${tone(a.trust)}`}>
              <small>{up(a.w.his)} trust in you</small><strong>{a.trust}</strong>
              <p>{a.effect === 0 ? `No effect on ${a.w.his} clients yet` : `${a.effect > 0 ? "+" : ""}${a.effect} interest when ${a.w.his} clients weigh your offers`}</p>
            </div>
          </header>
          {a.owed ? <Favour a={a} send={send} /> : null}
          <div className="agt-cols">
            <div>
              <h3>What {a.w.he} tells you</h3>
              {!a.talks ? <p>Nothing yet. At {a.need} trust {a.w.he} tells you what {a.w.his} clients on other clubs would want from you next summer.</p> : a.tips.length ? (
                <ul className="agt-tips">
                  {a.tips.map((t) => (
                    <li key={t.id}>
                      <b>{t.name}, {t.ovr} <small>{t.club}, contract ends this year</small></b>
                      <span>Wants <b>${t.want.toFixed(1)}M</b> for {t.years} {t.years === 1 ? "year" : "years"}{t.no ? ". Will not sign with you" : ""}</span>
                      {t.good && !t.no ? <em className="is-good">{t.good}</em> : null}
                      {t.bad ? <em className="is-bad">{t.bad}</em> : null}
                    </li>
                  ))}
                </ul>
              ) : <p>None of {a.w.his} good clients on other clubs has a contract that ends this year.</p>}
            </div>
            <div>
              <h3>{up(a.w.his)} players on your club</h3>
              {a.yours.length ? (
                <ul className="agt-men">{a.yours.map((p) => <li key={p.id}><b>{p.ovr}</b><span>{p.name}</span><em className={p.out ? "is-bad" : ""}>{p.out ? "Wants out" : p.years === 1 ? "Last year" : `${p.years} years`}</em></li>)}</ul>
              ) : <p>None.</p>}
              <h3>{up(a.w.his)} biggest stars</h3>
              <ul className="agt-men">{a.stars.map((p) => <li key={p.name}><b>{p.ovr}</b><span>{p.name}</span><em>{p.club}</em></li>)}</ul>
            </div>
            <div>
              <h3>Why {a.w.he} feels this way</h3>
              {a.log.length ? <ul className="agt-log">{a.log.map((r, i) => <li key={i}><b className={r.points > 0 ? "is-good" : r.points < 0 ? "is-bad" : ""}>{r.points > 0 ? "+" : ""}{r.points || "–"}</b><span>{r.text}</span></li>)}</ul> : <p>You have not done business with {a.w.him} yet.</p>}
              <h3>What moves {a.w.him}</h3>
              <ul className="agt-log">
                <li><b className="is-good">+</b><span>Fair contracts, promises kept, a new club for a player who wants out</span></li>
                <li><b className="is-bad">–</b><span>Very low offers, buyouts, waivers, trading a man soon after he signed</span></li>
              </ul>
            </div>
          </div>
        </section>
      </div>
    </div>
  );
}
