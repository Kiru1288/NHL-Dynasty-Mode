import React, { useRef, useState } from "react";

/* GM Office, "Your people": four staff who say what will happen, and a record of who was right (backend: services/front_office.py). */

const pct = (r, n) => (n ? Math.round((100 * r) / n) : null);
const tone = (r, n) => (n < 3 ? "even" : r / n >= 0.6 ? "good" : r / n >= 0.42 ? "even" : "bad");
const m = (v) => `$${Number(v).toFixed(1)}M`;

function Call({ c, act }) {
  const state = c.void ? "void" : c.right === true ? "good" : c.right === false ? "bad" : "open";
  return (
    <li className={`ppl-call is-${state}`}>
      <strong>{state === "open" ? "?" : state === "good" ? "✓" : state === "bad" ? "✗" : "–"}</strong>
      <div>
        <h3>{c.title}{c.club ? <small>{c.club}{c.ovr ? `, overall ${c.ovr}` : ""}</small> : null}</h3>
        <p>{state === "open" ? c.why : `${c.result}.`}</p>
        <p className="ppl-when">{state === "open" ? `We will know ${c.when}.` : state === "good" ? "Right." : state === "bad" ? "Wrong." : "Does not count."}{c.backed ? " You backed this one." : ""}</p>
      </div>
      {c.can_back ? <button type="button" className="gmo-btn" onClick={() => act({ do: "back", id: c.id })}>Back this call</button> : null}
    </li>
  );
}

export default function PeopleDesk({ data, act, reload }) {
  const d = data.people_desk;
  const [role, setRole] = useState(d.offer?.role || d.people[0].role);
  const [shop, setShop] = useState(false);
  const one = useRef(null);
  const p = d.people.find((x) => x.role === role) || d.people[0];
  const send = async (body) => { const r = await act({ action: "people", ...body }); if (r?.ok) { setShop(false); reload(); } };
  const pick = (x) => {
    setRole(x);
    setShop(false);
    if (window.innerWidth <= 860) setTimeout(() => one.current?.scrollIntoView({ block: "start" }), 30);
  };
  const poor = d.fund < d.hire_cost;
  return (
    <div className="agt ppl">
      {d.offer ? (
        <section className="agt-ask">
          <div>
            <small>{d.offer.title}</small>
            <h2>The {d.offer.club} want {d.offer.name}</h2>
            <p>You have {d.offer.days} {d.offer.days === 1 ? "day" : "days"} to answer. After that {d.offer.name} leaves.</p>
          </div>
          <div>
            <button type="button" className="gmo-btn gmo-btn--go" disabled={d.fund < d.keep_cost} onClick={() => send({ do: "keep" })}>Keep for {m(d.keep_cost)}</button>
            <button type="button" className="gmo-btn" onClick={() => send({ do: "goodbye" })}>Say goodbye</button>
            <p>It comes out of your facilities money. You have {m(d.fund)}.</p>
          </div>
        </section>
      ) : null}
      <div className="agt-main">
        <nav className="agt-list" aria-label="Your people">
          {d.people.map((x) => (
            <button type="button" key={x.role} aria-pressed={x.role === p.role} className={`is-${tone(x.right, x.of)}${x.role === p.role ? " is-on" : ""}`} onClick={() => pick(x.role)}>
              <strong>{x.of ? `${x.right}/${x.of}` : "–"}</strong>
              <span><b>{x.title}</b><em>{x.name}</em></span>
              <small>{x.of ? "right with you" : "No answers yet"}{x.open.length ? <i>{x.open.length} open</i> : null}</small>
            </button>
          ))}
          {d.backed[0] + d.backed[1] ? <p className="ppl-you">Calls you backed: <b>{d.backed[0]} right, {d.backed[1]} wrong</b></p> : null}
        </nav>
        <section className="agt-one" key={p.role} ref={one}>
          <header>
            <div><small>{p.title}, {p.watches.toLowerCase()}</small><h2>{p.name}</h2><p>{p.style}. {p.also}.</p></div>
            <div className={`agt-trust is-${tone(p.right, p.of)}`}>
              <small>Right with you</small><strong>{p.of ? `${pct(p.right, p.of)}%` : "–"}</strong>
              <p>{p.of ? `${p.right} of ${p.of} calls. ` : "No call has been decided yet. "}{p.before[1] ? `${p.before[0]} of ${p.before[1]} before you.` : "New to this job."}</p>
            </div>
          </header>
          {shop ? (
            <div className="ppl-shop">
              <h3>Who could take over</h3>
              <p>Nobody knows how good they really are. Their old record is the best clue. A change costs {m(d.hire_cost)} of facilities money. You have {m(d.fund)}.</p>
              <ul>
                {p.pool.map((y) => (
                  <li key={y.name}>
                    <strong>{pct(y.before[0], y.before[1])}%</strong>
                    <span><b>{y.name}</b>{y.style}. Right {y.before[0]} times out of {y.before[1]}.</span>
                    <button type="button" className="gmo-btn gmo-btn--go" disabled={poor} onClick={() => send({ do: "hire", role: p.role, name: y.name })}>Hire</button>
                  </li>
                ))}
              </ul>
              <button type="button" className="gmo-btn" onClick={() => setShop(false)}>Keep {p.name}</button>
            </div>
          ) : (
            <>
              <div>
                <h3>What {p.name} says will happen</h3>
                {p.open.length ? <ul className="ppl-calls">{p.open.map((c) => <Call key={c.id} c={c} act={send} />)}</ul> : <p>Nothing right now. The next call comes during the season.</p>}
                {p.open.some((c) => c.can_back) ? <p className="ppl-tip">Back a call if you believe it. When it comes true the owner trusts you more. When it does not, a little less.</p> : null}
              </div>
              {p.past.length ? <div><h3>What happened</h3><ul className="ppl-calls">{p.past.map((c) => <Call key={c.id} c={c} act={send} />)}</ul></div> : null}
              <div className="job-row">
                <button type="button" className="gmo-btn" disabled={p.wait > 0} onClick={() => setShop(true)}>{p.wait > 0 ? `New here. You can change again in ${p.wait} days` : `Replace ${p.name}`}</button>
              </div>
            </>
          )}
        </section>
      </div>
    </div>
  );
}
