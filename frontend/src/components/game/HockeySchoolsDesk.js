import React, { useState } from "react";
import PlayerHeadshot from "../PlayerHeadshot";
import { ensurePlayerHeadshotFields } from "../../utils/playerHeadshots";

/* GM Office, "Hockey schools": build one abroad, and its kids turn up in the draft (backend: services/hockey_schools.py). */

const kids = (n) => `${n} kid${n === 1 ? "" : "s"}`;
const money = (v) => `$${Number(v).toFixed(1)}M`;

function Kid({ k }) {
  return (
    <li className={`aft-row${k.mine ? " is-mine" : ""}`}>
      {k.pos ? <span className="fd-face"><PlayerHeadshot player={ensurePlayerHeadshotFields({ player_id: k.id, name: k.name, position: k.pos, age: k.age, ...(k.face || {}) })} size="md" flag={null} number={null} showFlag={false} /></span> : <span />}
      <span><b>{k.name}</b>{k.pos ? `${k.pos}, ${k.age} years. ${k.where}` : k.where}</span>
      {k.pos ? <strong>{k.ovr}<small>now</small></strong> : <span />}
      {k.pos ? <strong className="is-top">{k.pot}<small>real ceiling</small></strong> : <span />}
    </li>
  );
}

function Offer({ g, d, send }) {
  const [place, setPlace] = useState(g.places[0]?.key || "");
  const poor = d.fund < g.cost;
  return (
    <div className="sch-offer">
      <h3>{g.name}</h3>
      <ul>
        <li><b>1 kid</b> in the first draft, later up to <b>{g.kids}</b></li>
        <li>Each gets <b>+{g.lift}</b> on his ceiling</li>
      </ul>
      <select aria-label={`${g.name}: place`} value={place} onChange={(e) => setPlace(e.target.value)}>{g.places.map((p) => <option key={p.key} value={p.key}>{p.city}, {p.land}</option>)}</select>
      <button type="button" className="gmo-btn gmo-btn--go" disabled={!d.left || poor || !place} onClick={() => send({ do: "open", place })}>{!d.left ? `Limit: ${d.max} schools` : poor ? `Costs ${money(g.cost)}` : `Open for ${money(g.cost)}`}</button>
    </div>
  );
}

export default function HockeySchoolsDesk({ data, act, reload }) {
  const d = data.school;
  const [sure, setSure] = useState("");
  const send = async (body) => { const r = await act({ action: "school", ...body }); if (r?.ok) { setSure(""); reload(); } };
  return (
    <div className="agt sch">
      <section className="agt-ask sch-top">
        <div>
          <h2>{d.mine.length ? "Your schools" : "Build a hockey school"}</h2>
          <p>Its kids grow up as fans of your club. You know their real ceiling before the draft, and all their life they like your club more and ask you for 6% less.</p>
        </div>
        <strong>{money(d.fund)}<small>in the building fund</small></strong>
      </section>
      {d.mine.map((x) => (
        <section key={x.place} className="agt-one">
          <header className="sch-head">
            <div><h2>{x.city}, {x.land}</h2><p>Open since {x.since}. Next season: up to {kids(x.next)} in the draft.</p></div>
            <button type="button" className="gmo-btn" onClick={() => (sure === x.place ? send({ do: "close", place: x.place }) : setSure(x.place))}>{sure === x.place ? "Yes, close it" : "Close the school"}</button>
          </header>
          {x.kids.length ? <ul className="aft-list">{x.kids.map((k) => <Kid key={k.id} k={k} />)}</ul> : <p>No kid was good enough for this year's draft.</p>}
        </section>
      ))}
      {d.left ? (
        <section className="agt-one">
          <h2>Where do you want {d.mine.length ? "the next one" : "it"}?</h2>
          <div className="sch-offers">{d.groups.map((g) => <Offer key={g.name} g={g} d={d} send={send} />)}</div>
          <p>The money is the same fund that pays for your facilities. You get new money every season.</p>
        </section>
      ) : null}
      {d.rivals.length ? (
        <section className="agt-one">
          <h2>Schools of other clubs</h2>
          <ul className="sch-rivals">{d.rivals.map((r) => <li key={`${r.club}${r.city}`}><b>{r.club}</b>{r.city}, {r.land}</li>)}</ul>
        </section>
      ) : null}
    </div>
  );
}
