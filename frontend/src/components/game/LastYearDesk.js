import React from "react";

/* GM Office, "One last year": the old stars who say goodbye this season, yours and the others (backend: services/last_dance.py). */

const last = (n) => String(n || "").split(" ").slice(-1)[0];
const when = (n) => (n <= 0 ? "today" : n === 1 ? "tomorrow" : `in ${n} days`);

function Numbers({ m }) {
  const t = m.totals || {};
  const rows = m.goalie ? [["Games", t.gp], ["Wins", t.w], ["Shutouts", t.so]] : [["Games", t.gp], ["Goals", t.g], ["Points", t.pts]];
  return <dl>{rows.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{(v || 0).toLocaleString("en-US")}</dd></div>)}</dl>;
}

function Man({ m, Face, go }) {
  const season = m.goalie ? `${m.line.w} wins in ${m.line.gp} games` : `${m.line.g} goals and ${m.line.a} assists in ${m.line.gp} games`;
  return (
    <section className={`agt-one lst-man${m.here ? " is-here" : ""}`}>
      <header>
        <Face p={m} size="lg" />
        <div><h2>{m.name}</h2><p>{m.age} years old{m.seasons > 1 ? `, ${m.seasons} seasons` : ""}, {m.here ? "your club" : m.club}</p></div>
        {m.totals?.gp ? <Numbers m={m} /> : null}
      </header>
      {m.choices.length ? (
        <>
          <p><b>"This is my last year."</b> He told you first. If you say nothing in {m.days} days, he goes without a fuss.</p>
          <ul className="lst-acts">{m.choices.map((c) => <li key={c.key}><button type="button" className="gmo-btn" onClick={() => go({ pid: m.pid, what: c.key })}>{c.label}</button><p>{c.does}</p></li>)}</ul>
        </>) : m.wait ? (
          <>
            <p><b>He plays in your rink for the last time {when(m.visit)}.</b> Stop the game for a minute and let the building stand up for him?</p>
            <ul className="lst-acts">
              <li><button type="button" className="gmo-btn gmo-btn--go" onClick={() => go({ pid: m.pid, what: "yes" })}>Honour him</button><p>Your fans love it, his GM is friendlier, and more people come. He plays better that night.</p></li>
              <li><button type="button" className="gmo-btn" onClick={() => go({ pid: m.pid, what: "no" })}>Just play</button><p>Two points are two points.</p></li>
            </ul>
          </>) : (
          <ul className="lst-facts">
            <li><b>This season</b>{season}</li>
            {m.next && m.next.left <= 60 ? <li><b>Still to reach</b>{m.next.target} {m.next.stat}. {m.next.left} to go</li> : null}
            {m.plan_label ? <li><b>Your deal with him</b>{m.plan_label}{m.kid ? `: ${m.kid}` : ""}{m.wish.length ? `: ${m.wish.join(", ")}` : ""}</li> : null}
            {m.here && m.home != null && m.home <= 10 ? <li><b>Home games left</b>{m.home}</li> : null}
            {!m.here ? <li><b>Last visit to you</b>{m.visit == null ? "Over" : when(m.visit)}{m.honour ? ". You honour him" : ""}</li> : null}
          </ul>)}
    </section>
  );
}

export default function LastYearDesk({ data, act, reload, Face }) {
  const d = data.last;
  const go = async (body) => { const r = await act({ action: "last", ...body }); if (r?.ok) reload(); };
  return (
    <div className="agt lst">
      {d.men.length ? d.men.map((m) => <Man key={m.pid} m={m} Face={Face} go={go} />) : (
        <section className="agt-one"><h2>Nobody is saying goodbye</h2><p>{d.early ? "In the first weeks of the season, old stars say whether this is their last one." : "No big name has called this his last season."} When it is one of yours, you decide how he goes.</p></section>)}
      {d.log.length ? (
        <section className="agt-one">
          <h2>How they went</h2>
          <ul className="bld-log">{d.log.map((x, i) => <li key={i} className={x.good === true ? "is-good" : x.good === false ? "is-bad" : ""}><b>{last(x.name)}, {x.season}</b><span>{x.text}</span></li>)}</ul>
        </section>) : null}
    </div>
  );
}
