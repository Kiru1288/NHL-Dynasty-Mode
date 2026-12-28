import React, { useState } from "react";

/* GM Office, "Shootout list": the five names on the coach's card, and the practice that shows who keeps his nerve (backend: services/shootout_list.py). */

const TONE = { "Ice cold": "is-good", "Freezes up": "is-bad" };

function Night({ x }) {
  return (
    <li className={x.won ? "is-good" : "is-bad"}>
      <b>{x.won ? "Won" : "Lost"} against the {x.club}</b>
      <ol>{x.rounds.map((r, i) => <li key={i}><span className={r.goal ? "is-in" : ""}>{r.name} {r.goal ? "scored" : "missed"}</span>{r.them ? <span className={r.against ? "is-in" : ""}>{r.them} {r.against ? "scored" : "missed"}</span> : null}</li>)}</ol>
    </li>
  );
}

export default function ShootoutDesk({ data, act, reload, Face }) {
  const d = data.shots;
  const [test, setTest] = useState([]);
  const listed = d.men.filter((m) => m.spot).sort((a, b) => a.spot - b.spot).map((m) => m.id);
  const save = async (ids) => { const r = await act({ action: "shots", what: "list", ids }); if (r?.ok) reload(); };
  const practise = async () => { const r = await act({ action: "shots", what: "test", ids: test }); if (r?.ok) { setTest([]); reload(); } };
  const toggle = (id) => setTest((t) => (t.includes(id) ? t.filter((x) => x !== id) : t.length < d.test ? [...t, id] : t));
  const up = (i) => { const n = [...listed]; [n[i - 1], n[i]] = [n[i], n[i - 1]]; save(n); };
  return (
    <div className="agt lst sho">
      <section className="agt-one">
        <h2>{d.mine ? "Your shooters" : "The coach picks"}</h2>
        <p>{d.mine ? "They go in this order, in every shootout. The first three nearly always decide it." : "Best hands first. But hands are not nerve. Pick your own men from the list below."}{d.won + d.lost ? ` This season: ${d.won} won, ${d.lost} lost.` : ""}</p>
        <ol className="sho-card">
          {d.card.map((p, i) => (
            <li key={p.id} className={p.yours ? "is-here" : ""}>
              <i>{i + 1}</i><Face p={p} size="lg" /><b>{p.name}</b>
              {p.yours ? (
                <div>
                  <button type="button" className="gmo-btn" disabled={listed.indexOf(p.id) < 1} aria-label={`Move ${p.name} up`} onClick={() => up(listed.indexOf(p.id))}>Earlier</button>
                  <button type="button" className="gmo-btn" aria-label={`Take ${p.name} off the list`} onClick={() => save(listed.filter((x) => x !== p.id))}>Off</button>
                </div>) : <span>Coach's pick</span>}
            </li>))}
        </ol>
      </section>
      <section className="agt-one">
        <h2>Who keeps his nerve?</h2>
        <p>{d.wait ? `Next shootout practice in ${d.wait} ${d.wait === 1 ? "day" : "days"}.` : `One practice a week shows you the nerve of ${d.test} men. Tick them, then hold it.`} The chance is against an average goalie.</p>
        {!d.wait ? <button type="button" className="gmo-btn gmo-btn--go sho-go" disabled={!test.length} onClick={practise}>Hold practice ({test.length} of {d.test})</button> : null}
        <ul className="sho-men">
          {d.men.map((m) => (
            <li key={m.id} className={m.out ? "is-out" : ""}>
              <Face p={m} />
              <span><b>{m.name}</b>{m.out ? "Not available" : m.rec ? `${m.rec[0]} of ${m.rec[1]} in shootouts` : "No attempts yet"}</span>
              <span className="sho-hands"><b>{m.hands}</b>Hands</span>
              <span className={`sho-nerve ${TONE[m.nerve] || ""}`}>{m.nerve ? <><b>{m.nerve}</b>Nerve</> : !d.wait && !m.out ? <label><input type="checkbox" checked={test.includes(m.id)} disabled={!test.includes(m.id) && test.length >= d.test} onChange={() => toggle(m.id)} />Test him</label> : <><b>?</b>Nerve</>}</span>
              <span className="sho-odds"><b>{m.chance}%{m.nerve ? "" : "?"}</b>Scores</span>
              {m.spot ? <em>Shooter {m.spot}</em> : <button type="button" className="gmo-btn" disabled={listed.length >= d.size || m.out} onClick={() => save([...listed, m.id])}>Add</button>}
            </li>))}
        </ul>
      </section>
      {d.log.length ? <section className="agt-one"><h2>Last shootouts</h2><ul className="sho-log">{d.log.map((x, i) => <Night key={i} x={x} />)}</ul></section> : null}
    </div>
  );
}
