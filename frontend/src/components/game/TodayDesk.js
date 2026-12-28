import React from "react";

/* GM Office, "Today": what waits for you, most urgent first, and what you could do (backend: services/office_today.py). */

function Row({ r, go }) {
  const d = r.days;
  return (
    <li className={d == null ? "no-days" : ""}>
      {d == null ? null : <span className={`tdy-days${d <= 1 ? " is-now" : ""}`}>{d <= 0 ? <b>Now</b> : <><b>{d}</b>{d === 1 ? "day left" : "days left"}</>}</span>}
      <div><b>{r.title}</b>{r.text}</div>
      <button type="button" className={`gmo-btn${r.must ? " gmo-btn--go" : ""}`} onClick={() => go(r.tab)}>{r.button}</button>
    </li>
  );
}

export default function TodayDesk({ data, go }) {
  const { must, could, more } = data.today;
  return (
    <div className="agt tdy">
      <section className="agt-one">
        <h2>{must.length ? `${must.length} ${must.length === 1 ? "thing needs" : "things need"} an answer` : "Nobody is waiting for you"}</h2>
        {must.length ? <ul>{must.map((r, i) => <Row key={r.tab + i} r={r} go={go} />)}</ul> : <p>Play the next day, or try something below.</p>}
      </section>
      {could.length ? <section className="agt-one"><h2>If you have a minute</h2><ul>{could.map((r, i) => <Row key={r.tab + i} r={r} go={go} />)}</ul>{more ? <p>{more} more when these are done.</p> : null}</section> : null}
    </div>
  );
}
