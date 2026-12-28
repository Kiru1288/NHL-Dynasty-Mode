import React, { useState } from "react";
import { TeamLogoMark } from "../../screens/statsCentral/cells";

/* GM Office, "Bad blood": who hurt whom, what you do about it, and which clubs hate you (backend: services/bad_blood.py). */

const last = (n) => String(n || "").split(" ").slice(-1)[0];
const when = (n) => (n <= 0 ? "today" : n === 1 ? "tomorrow" : `in ${n} days`);

function Feud({ f, Face, go }) {
  const [man, setMan] = useState(null);
  const them = f.side === "them";
  const picked = f.fighters.find((x) => x.id === man) || f.fighters[0];
  return (
    <section className="agt-one bld-case">
      <div className="bld-top">
        <figure><Face p={f.villain_card} size="lg" /><figcaption><b>{f.villain_name}</b>{them ? f.club : "Your player"}</figcaption></figure>
        <span className="bld-hurt">hurt</span>
        <figure><Face p={f.victim_card} size="lg" /><figcaption><b>{f.victim_name}</b>{them ? "Your player" : f.club}</figcaption></figure>
        <div className="bld-when"><strong>{when(f.in)}</strong><span>{f.home ? "at home" : "away"} against the {f.club}</span></div>
      </div>
      <p>{f.text}{f.banned ? ` The league banned him for ${f.banned} game${f.banned === 1 ? "" : "s"}.` : ""}</p>
      {f.plan ? <p className="bld-plan"><b>Your plan: {f.plan_label}.</b>{f.man_name && f.plan === "fight" ? ` ${f.man_name} does it.` : ""}</p> : (
        <>
          <ul className="bld-acts">{f.choices.map((c, i) => (
            <li key={c.key}>
              <button type="button" className={`gmo-btn${i ? "" : " gmo-btn--go"}`} disabled={c.key === "fight" && !picked} onClick={() => go({ id: f.id, what: c.key, man: c.key === "fight" ? picked.id : "" })}>{c.label}</button>
              <p>{c.does}</p>
              {c.key === "fight" ? (
                <div className="bld-men" role="radiogroup" aria-label={`Who fights ${last(f.villain_name)}`}>{f.fighters.map((x) => (
                  <button key={x.id} type="button" role="radio" aria-checked={x === picked} onClick={() => setMan(x.id)}><Face p={x} size="sm" /><span><b>{last(x.name)}</b><small>Wins {x.odds}%, loses {70 - x.odds}%</small></span></button>))}</div>) : null}
            </li>))}</ul>
          <small className="bld-none">Say nothing: {f.nobody}</small>
        </>)}
    </section>
  );
}

export default function BloodDesk({ data, act, reload, Face }) {
  const d = data.blood;
  const go = async (body) => { const r = await act({ action: "blood", ...body }); if (r?.ok) reload(); };
  return (
    <div className="agt bld">
      {d.open.map((f) => <Feud key={f.id} f={f} Face={Face} go={go} />)}
      {d.open.length ? null : <section className="agt-one"><h2>No scores to settle</h2><p>When somebody hurts one of your men, or yours hurts one of theirs, you decide here what happens at the next meeting.</p></section>}
      {d.foes.length ? (
        <section className="agt-one">
          <h2>Who hates you</h2>
          <p>A hot opponent fills your building. It cools down over the summer.</p>
          <ul className="bld-foes">{d.foes.map((x) => (
            <li key={x.tid} className={x.heat >= d.hot ? "is-hot" : ""}>
              <TeamLogoMark team={{ team_id: x.tid, id: x.tid, abbreviation: x.abbr, abbr: x.abbr, name: x.name }} size="table" />
              <b>{x.name}</b><i><u style={{ width: `${x.heat}%` }} /></i><strong>{x.heat}</strong>
              <small>{x.next == null ? "No more games" : `Next: ${when(x.next)}`}</small>
            </li>))}</ul>
        </section>) : null}
      {d.log.length ? (
        <section className="agt-one">
          <h2>How it ended</h2>
          <ul className="bld-log">{d.log.map((x, i) => <li key={i} className={x.good === true ? "is-good" : x.good === false ? "is-bad" : ""}><b>{x.club}</b><span>{x.text}</span></li>)}</ul>
        </section>) : null}
    </div>
  );
}
