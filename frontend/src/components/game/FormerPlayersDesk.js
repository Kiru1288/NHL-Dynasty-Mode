import React, { useState } from "react";
import PlayerHeadshot from "../PlayerHeadshot";
import { ensurePlayerHeadshotFields } from "../../utils/playerHeadshots";

/* GM Office, "Former players": who wants to work for you, who teaches whom, and who runs a rival club (backend: services/after_hockey.py). */

const mood = (v) => (v >= 40 ? ["Loves you", "good"] : v >= 12 ? ["Likes you", "good"] : v <= -30 ? ["Never forgave you", "bad"] : v <= -8 ? ["Holds a grudge", "bad"] : ["No opinion of you", ""]);
const GROUP = { F: "forward", D: "defender", G: "goalie" };

function Face({ r }) {
  return <span className="fd-face"><PlayerHeadshot player={ensurePlayerHeadshotFields({ player_id: r.id, name: r.name, position: r.pos, age: r.age, ...(r.face || {}) })} size="md" flag={null} number={null} showFlag={false} /></span>;
}

function Mood({ r }) {
  const [word, tone] = mood(r.bond);
  return <span className={`aft-mood ${tone ? `is-${tone}` : ""}`}><b>{word}</b>{r.why}</span>;
}

function Pupils({ kids, group, value, onChange, label }) {
  const list = kids.filter((k) => k.group === group);
  if (!list.length) return <p>You have no {GROUP[group]} aged 23 or younger who needs a teacher.</p>;
  return (
    <select aria-label={label} value={value} onChange={(e) => onChange(e.target.value)}>
      {list.map((k) => <option key={k.id} value={k.id}>{k.name}, {k.age} years, {k.ovr} overall</option>)}
    </select>
  );
}

function Ask({ r, d, send }) {
  const first = d.kids.find((k) => k.group === r.group)?.id || "";
  const [kid, setKid] = useState(first);
  const [role, setRole] = useState("kids");
  return (
    <section className="agt-ask aft-ask">
      <header>
        <Face r={r} />
        <div><h2>{r.name} wants to stay</h2><p>He has retired with {r.line}. {r.why}.</p></div>
      </header>
      <div className="aft-ways">
        <div>
          <h3>Teach one player</h3>
          <p>{r.teach}. His student gains about {r.gain} extra overall {r.gain === "1" ? "point" : "points"} a year, up to his ceiling.</p>
          <Pupils kids={d.kids} group={r.group} value={kid} onChange={setKid} label="Student" />
          <button type="button" className="gmo-btn gmo-btn--go" disabled={!kid || d.full} onClick={() => send({ do: "teach", id: r.id, kid })}>{d.full ? "You have 3 teachers" : "Make him a teacher"}</button>
        </div>
        <div>
          <h3>Scout for you</h3>
          <p>Nobody knows yet how good his eye is. He takes over from {d.staff[role]}.</p>
          <select aria-label="Job" value={role} onChange={(e) => setRole(e.target.value)}><option value="kids">Prospect scout</option><option value="pros">Pro scout</option></select>
          <button type="button" className="gmo-btn gmo-btn--go" onClick={() => send({ do: "scout", id: r.id, role })}>Make him a scout</button>
        </div>
      </div>
      <button type="button" className="gmo-btn" onClick={() => send({ do: "no", id: r.id })}>Say goodbye</button>
    </section>
  );
}

function Teacher({ r, d, send }) {
  const [swap, setSwap] = useState(false);
  const [kid, setKid] = useState(d.kids.find((k) => k.group === r.group)?.id || "");
  const up = r.kid ? r.kid.ovr - r.kid.start : 0;
  return (
    <li className="aft-pair">
      <div><Face r={r} /><span><b>{r.name}</b>{r.kid?.given ? `Gave him ${r.kid.given} ${r.kid.given === 1 ? "point" : "points"} so far` : r.teach}</span></div>
      <i aria-label="teaches" />
      {r.kid ? (
        <div><Face r={r.kid} /><span><b>{r.kid.name}</b>{r.kid.pos}, {r.kid.age} years</span><strong className={up > 0 ? "is-good" : up < 0 ? "is-bad" : ""}>{r.kid.ovr}<small>{r.kid.done ? "Nothing left to learn" : up ? `was ${r.kid.start}` : "overall"}</small></strong></div>
      ) : <div className="is-empty"><span><b>Needs a student</b>{r.last ? `${r.last} has moved on.` : ""}</span></div>}
      {swap || !r.kid ? (
        <div className="aft-swap">
          <Pupils kids={d.kids} group={r.group} value={kid} onChange={setKid} label="New student" />
          <button type="button" className="gmo-btn gmo-btn--go" disabled={!kid} onClick={() => send({ do: "teach", id: r.id, kid })}>Teach him</button>
          <button type="button" className="gmo-btn" onClick={() => send({ do: "stop", id: r.id })}>Let {r.name} go</button>
        </div>
      ) : <button type="button" className="gmo-btn" onClick={() => setSwap(true)}>Change</button>}
    </li>
  );
}

export default function FormerPlayersDesk({ data, act, reload }) {
  const d = data.after;
  const send = async (body) => { const r = await act({ action: "after", ...body }); if (r?.ok) reload(); };
  const idle = !d.asks.length && !d.tutors.length && !d.scouts.length;
  return (
    <div className="agt aft">
      {d.asks.map((r) => <Ask key={r.id} r={r} d={d} send={send} />)}
      {d.tutors.length || d.scouts.length ? (
        <section className="agt-one">
          <h2>Working for you</h2>
          <ul className="aft-list">
            {d.tutors.map((r) => <Teacher key={`${r.id}${r.kid?.id || ""}`} r={r} d={d} send={send} />)}
            {d.scouts.map((r) => <li key={r.id} className="aft-row"><Face r={r} /><span><b>{r.name}</b>{r.job}. His calls are under Your people.</span></li>)}
          </ul>
        </section>
      ) : null}
      {idle ? (
        <section className="agt-ask"><div>
          <h2>Treat them well now, they may work for you later</h2>
          <p>Players who liked it here ask you for a job when they retire. They can teach a young player or scout. Some others become coaches and general managers, and they remember what you did.</p>
        </div></section>
      ) : null}
      <div className="aft-two">
        <section className="agt-one">
          <h2>Close to the end</h2>
          {d.soon.length ? (
            <ul className="aft-list">{d.soon.map((r) => <li key={r.id} className="aft-row"><Face r={r} /><span><b>{r.name}</b>{r.pos}, {r.age} years, {r.ovr} overall</span><Mood r={r} /></li>)}</ul>
          ) : <p>Nobody on your team is 33 or older.</p>}
        </section>
        <section className="agt-one">
          <h2>Around the league</h2>
          {d.world.length ? (
            <ul className="aft-list">{d.world.map((r) => <li key={r.id} className={`aft-row${r.mine ? " is-mine" : ""}`}><Face r={r} /><span><b>{r.name}</b>{r.job}, {r.club}</span><Mood r={r} /></li>)}</ul>
          ) : <p>No former player has a job at another club yet. The first ones come after a summer or two.</p>}
        </section>
      </div>
    </div>
  );
}
