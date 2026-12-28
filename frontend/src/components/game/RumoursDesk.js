import React, { useMemo, useState } from "react";

/* GM Office, "Draft rumours": lie about a prospect, and check what others say (backend: services/draft_rumours.py). */

const KIND = {
  doubt: ["Talk him down", "Clubs that believe it rate him lower. He can fall to you."],
  hype: ["Talk him up", "Clubs that believe it want him more. One takes him early, and a better man falls."],
};

function Teller({ d, send }) {
  const [id, setId] = useState("");
  const [find, setFind] = useState("");
  const [kind, setKind] = useState("doubt");
  const [way, setWay] = useState("quiet");
  const shown = useMemo(() => d.names.filter((n) => !find || String(n.name).toLowerCase().includes(find.toLowerCase())).slice(0, 60), [d.names, find]);
  const who = d.names.find((n) => n.id === id);
  const w = d.ways.find((x) => x.key === way);
  return (
    <div className="rum-tell">
      <div className="rum-step">
        <h3>1. Who is it about?</h3>
        <input aria-label="Search a prospect" placeholder="Search a name" value={find} onChange={(e) => setFind(e.target.value)} />
        <ul className="rum-names">{shown.map((n) => <li key={n.id}><button type="button" aria-pressed={n.id === id} className={n.id === id ? "is-on" : ""} onClick={() => setId(n.id)}><b>#{n.rank}</b><span>{n.name}</span><i>{n.pos}</i></button></li>)}</ul>
      </div>
      <div className="rum-step">
        <h3>2. What do you say?</h3>
        {Object.entries(KIND).map(([k, [name, text]]) => <button key={k} type="button" aria-pressed={k === kind} className={`rum-pick${k === kind ? " is-on" : ""}`} onClick={() => setKind(k)}><b>{name}</b>{text}</button>)}
        <h3>3. Who do you tell?</h3>
        {d.ways.map((x) => <button key={x.key} type="button" aria-pressed={x.key === way} className={`rum-pick${x.key === way ? " is-on" : ""}`} onClick={() => setWay(x.key)}><b>{x.name}</b>About {x.believe} of {d.clubs} clubs believe it. {x.found}% chance you are found out.</button>)}
      </div>
      <div className="rum-step rum-end">
        <h3>If they find out</h3>
        <p>{kind === "doubt" ? "Everybody knows you want him and rates him higher. He never forgets the lie." : "Nobody believes your praise, and he drops a little."} Clubs trust you 25 points less.</p>
        <button type="button" className="gmo-btn gmo-btn--go" disabled={!who} onClick={() => send({ do: "tell", id, kind, way })}>{who ? `${KIND[kind][0].replace("him", who.name)}` : "Pick a prospect first"}</button>
        {who && w ? <p><b>#{who.rank} {who.name}</b>, {w.believe} clubs, {w.found}% risk.</p> : null}
      </div>
    </div>
  );
}

export default function RumoursDesk({ data, act, reload }) {
  const d = data.rumour;
  const send = async (body) => { const r = await act({ action: "rumour", ...body }); if (r?.ok) reload(); };
  return (
    <div className="agt rum">
      <section className="agt-ask rum-top">
        <div><h2>{d.open ? d.left ? `You can still spread ${d.left} ${d.left === 1 ? "rumour" : "rumours"}` : "You spread all your rumours" : "No rumours now"}</h2><p>{d.open ? "A good lie moves a prospect on the lists of other clubs before the draft." : "You can start again when the next season begins."}</p></div>
        <strong>{d.trust}<small>how much clubs trust you</small></strong>
      </section>
      {d.open && d.left ? <section className="agt-one"><h2>Spread a rumour</h2><Teller key={d.mine.length} d={d} send={send} /></section> : null}
      {d.mine.length ? (
        <section className="agt-one">
          <h2>Your rumours</h2>
          <ul className="rum-list">{d.mine.map((r) => <li key={r.id} className={r.found ? "is-bad" : ""}><b>#{r.rank}</b><span><b>{r.name}, {r.pos}</b>{r.kind === "doubt" ? "You talked him down." : "You talked him up."}</span><em>{r.found ? "Found out" : `About ${r.about} clubs believe it`}</em></li>)}</ul>
        </section>
      ) : null}
      {d.theirs.length ? (
        <section className="agt-one">
          <h2>What you hear about others</h2>
          <p>Some of this is true. Some of it is a lie by a club that wants him. Your scouts can check <b>{d.checks} more</b>.</p>
          <ul className="rum-list">{d.theirs.map((r) => (
            <li key={r.id} className={r.known ? (r.true ? "is-bad" : "is-good") : ""}>
              <b>#{r.rank}</b><span><b>{r.name}, {r.pos}</b>They say he {r.what}.</span>
              {r.known ? <em>{r.true ? "True. Stay away." : `A lie by the ${r.from}. He is good.`}</em> : <button type="button" className="gmo-btn" disabled={!d.checks} onClick={() => send({ do: "check", id: r.id })}>Check it</button>}
            </li>))}
          </ul>
        </section>
      ) : null}
      {d.old.length ? (
        <section className="agt-one">
          <h2>What your old rumours did</h2>
          <ul className="rum-list">{d.old.map((r, i) => <li key={i} className={r.found ? "is-bad" : (r.kind === "doubt" ? r.pick > r.rank : r.pick && r.pick < r.rank) ? "is-good" : ""}><b>{r.season}</b><span><b>{r.name}</b>You talked him {r.kind === "doubt" ? "down" : "up"}. {r.found ? "You were found out." : `${r.believed} clubs believed it.`}</span><em>{r.pick ? `Rated ${r.rank}, picked ${r.pick} by ${r.mine ? "you" : `the ${r.club}`}` : "Not picked"}</em></li>)}</ul>
        </section>
      ) : null}
    </div>
  );
}
