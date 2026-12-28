import React, { useState } from "react";
import { TeamLogoMark } from "../../screens/statsCentral/cells";

/* GM Office, "TV panel": four pundits pick the season, you pick against them (backend: services/tv_panel.py). */

const team = (o) => ({ team_id: o.team, id: o.team, abbreviation: o.abbr, abbr: o.abbr, name: o.name });
const first = (n) => n.split(" ")[0];
const pts = (n) => `${n} ${n === 1 ? "point" : "points"}`;

/** One question at a time while the picks are open. */
function Ask({ qs, people, send }) {
  const [at, setAt] = useState(() => Math.max(0, qs.findIndex((q) => !q.you)));
  const q = qs[at];
  const pick = async (o) => { await send({ q: q.id, option: o.id }); if (at < qs.length - 1) setAt(at + 1); };
  return (
    <section className="agt-one pan-ask">
      <nav aria-label="Questions">{qs.map((x, i) => <button key={x.id} type="button" className={`pan-dot${i === at ? " is-on" : ""}${x.you ? " is-done" : ""}`} aria-label={`Question ${i + 1}${x.you ? ", answered" : ""}`} aria-current={i === at} onClick={() => setAt(i)}>{i + 1}</button>)}</nav>
      <header><h2>{q.title}</h2><strong>{pts(q.pts)}</strong></header>
      <ul>{q.options.map((o) => (
        <li key={o.id}><button type="button" aria-pressed={q.you === o.id} className={`pan-opt${q.you === o.id ? " is-on" : ""}`} onClick={() => pick(o)}>
          {o.team ? <TeamLogoMark team={team(o)} size="table" /> : <i />}
          <b>{o.name}</b>
          <span>{q.you === o.id ? <em className="is-you">You</em> : null}{o.by.map((w) => <em key={w}>{first(people[w].name)}</em>)}</span>
        </button></li>))}
      </ul>
    </section>
  );
}

function Follow({ qs, people, score }) {
  const keys = Object.keys(people);
  const says = (q, id) => { const o = q.options.find((x) => x.id === id); return o ? o.abbr && q.id !== "scorer" ? o.abbr : o.name.split(" ").slice(q.id === "scorer" ? -1 : 0).join(" ") : "–"; };
  const by = (q, w) => q.options.find((o) => o.by.includes(w))?.id;
  const cell = (q, id) => <td key={q.id + id} className={q.now && id === q.now ? "is-hit" : ""}>{says(q, id)}</td>;
  return (
    <div className="pan-scroll"><table>
      <thead><tr><td>Question</td><td>{score ? "What happened" : "Right now"}</td><td className="is-me">You</td>{keys.map((w) => <td key={w}>{first(people[w].name)}</td>)}</tr></thead>
      <tbody>{qs.map((q) => <tr key={q.id}><td className="is-q">{q.title}<small>{pts(q.pts)}</small></td><td><b>{q.now_name || "Not yet"}</b></td>{q.id === "you" ? [q.you, ...keys.map((w) => by(q, w))].map((id, i) => <td key={i} className={q.now && id === q.now ? "is-hit" : ""}>{{ top: "Top 3", mid: "4th or 5th", low: "6th or lower" }[id] || "–"}</td>) : [cell(q, q.you), ...keys.map((w) => <React.Fragment key={w}>{cell(q, by(q, w))}</React.Fragment>)]}</tr>)}</tbody>
      {score ? <tfoot><tr><td className="is-q">Points</td><td /><td>{score.me}</td>{keys.map((w) => <td key={w}>{score[w]}</td>)}</tr></tfoot> : null}
    </table></div>
  );
}

export default function PanelDesk({ data, act, reload }) {
  const d = data.panel;
  if (d.none) return <div className="agt"><section className="agt-ask"><h2>The panel is not on yet</h2><p>Four people on television pick the season when training camp opens. You pick against them.</p></section></div>;
  const people = Object.fromEntries(d.people.map((p) => [p.key, p]));
  const send = async (body) => { const r = await act({ action: "panel", ...body }, { silent: true }); if (r?.ok) reload(); return r; };
  const done = d.qs.filter((q) => q.you).length;
  return (
    <div className="agt pan">
      <section className="agt-ask pan-top">
        <div>
          <h2>{d.done ? `Season ${d.season} is over` : d.open ? done < d.qs.length ? "Pick the season better than television" : "All your picks are in" : "Picks are closed"}</h2>
          <p>{d.open ? `${done} of ${d.qs.length} answered. You can change them until day 20 of the season.` : d.done ? "New picks when training camp opens." : "Green means right at this moment."}</p>
        </div>
        {d.said ? <strong>{d.said}<small>in the division, says the panel about the {d.club}</small></strong> : null}
      </section>
      {d.open ? <Ask qs={d.qs} people={people} send={send} /> : null}
      <section className="agt-one"><h2>{d.open ? "Everybody's picks" : d.done ? "Who was right" : "Who is right so far"}</h2><Follow qs={d.qs} people={people} score={d.done ? d.score : null} /></section>
      <section className="agt-one">
        <h2>The panel</h2>
        <ul className="pan-people">{d.people.map((p) => <li key={p.key}><b>{p.name}</b><span>{p.is}</span>{p.place ? <em>Has you {p.place}</em> : null}</li>)}</ul>
      </section>
      {d.past.length ? (
        <section className="agt-one">
          <h2>Every year</h2>
          <p>You beat the whole panel <b>{d.wins}</b> {d.wins === 1 ? "time" : "times"} and proved them wrong about your club <b>{d.wrong}</b> {d.wrong === 1 ? "time" : "times"}.</p>
          <ul className="pan-past">{d.past.map((y) => <li key={y.season} className={y.won ? "is-good" : ""}><b>{y.season}</b><span>{y.played ? `You: ${pts(y.me)}. ` : "You did not pick. "}Best on the panel: {people[y.best]?.name}, {y.top}.</span>{y.real ? <em>They said {y.said}, you finished {y.real}</em> : null}</li>)}</ul>
        </section>
      ) : null}
    </div>
  );
}
