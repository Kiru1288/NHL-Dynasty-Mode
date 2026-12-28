import React, { useState } from "react";

/* GM Office, "Facilities": five rooms, one fund, one project at a time. */

const m = (v) => `$${Number(v).toFixed(1)}M`;

export default function BuildingDesk({ data, act, reload }) {
  const b = data.building;
  const [open, setOpen] = useState("");
  const send = async (body) => { const r = await act({ action: "building", ...body }); if (r?.ok) { setOpen(""); reload(); } };
  const p = b.project;
  return (
    <div className="bld">
      <section className="bld-top">
        <div className="bld-fund">
          <small>Building fund</small>
          <strong>{m(b.fund)}</strong>
          <p>The owner added {m(b.grant)} this season.</p>
          <button type="button" className="gmo-btn" disabled={!b.ask.can} onClick={() => send({ do: "ask" })}>Ask for {m(b.ask.amount)} more</button>
          <p>{b.ask.can ? `Costs ${b.ask.trust} of the owner's trust. Once a season.` : b.ask.why}</p>
        </div>
        <div className="bld-now">
          <small>{p ? "Under construction" : "No project running"}</small>
          <h2>{p ? `${p.name}, ${p.kind === "up" ? `level ${p.to}` : "renovation"}` : b.auto ? "Your staff picks the next one" : "Pick a room to work on"}</h2>
          {p ? (
            <>
              <div className="job-bar" role="img" aria-label={`${p.days} days left`}><i style={{ width: `${Math.max(2, 100 - (p.days / p.total) * 100)}%` }} /></div>
              <p><b>{p.days} days left.</b> The next project can start when this one is done.</p>
            </>
          ) : <p>One project at a time. A room with no work for four seasons falls a level.</p>}
          <label className="job-safe">
            <input type="checkbox" checked={b.auto} onChange={(e) => send({ do: "auto", on: e.target.checked })} />
            <span>Let my staff pick the projects</span>
          </label>
        </div>
      </section>

      <section className="bld-rooms">
        {b.rooms.map((r) => (
          <article key={r.key} className={open === r.key ? "is-open" : ""}>
            <div className="bld-lvl" aria-label={`Level ${r.level} of 5`}>
              <strong>{r.level}</strong>
              <span>{[1, 2, 3, 4, 5].map((n) => <i key={n} className={n <= r.level ? "is-on" : ""} />)}</span>
            </div>
            <div className="bld-what">
              <h3>{r.name}</h3>
              <p>{r.now}</p>
              <em className={r.left <= 1 ? "is-old" : ""}>
                {r.level === 1 ? `${r.rank} of ${b.league.length} in the league` : r.left <= 1 ? "Falls a level after this season without work" : `${r.rank} of ${b.league.length} in the league. Good for ${r.left} more seasons`}
              </em>
            </div>
            {p ? null : <div className="bld-do">
              {r.up ? (
                <button type="button" className="gmo-btn gmo-btn--go" disabled={!r.up.can} onClick={() => (open === r.key + "up" ? send({ do: "start", room: r.key, kind: "up" }) : setOpen(r.key + "up"))}>
                  {open === `${r.key}up` ? "Yes, start building" : `Level ${r.level + 1}: ${m(r.up.cost)}`}
                </button>
              ) : <b>The best there is</b>}
              {r.up ? <small>{r.next}. {r.up.days} days</small> : null}
              {r.fix ? (
                <button type="button" className="gmo-btn" disabled={!r.fix.can} onClick={() => (open === r.key + "fix" ? send({ do: "start", room: r.key, kind: "fix" }) : setOpen(r.key + "fix"))}>
                  {open === `${r.key}fix` ? "Yes, renovate it" : `Renovate: ${m(r.fix.cost)}`}
                </button>
              ) : null}
            </div>}
            {p?.room === r.key ? <b className="bld-busy">Builders at work</b> : null}
          </article>
        ))}
      </section>

      <div className="bld-low">
        <section>
          <h3>Best buildings. You are {b.rank} of {b.league.length}</h3>
          <ol>
            {b.league.filter((x, i) => i < 6 || x.mine).map((x) => (
              <li key={x.team_id} className={x.mine ? "is-me" : ""}><b>{x.rank}</b><span>{x.abbr}</span><em>{x.best}</em><strong>{x.total}</strong></li>
            ))}
          </ol>
        </section>
        {b.log.length ? (
          <section>
            <h3>What changed</h3>
            <ul>{b.log.map((x, i) => <li key={i} className={x.good ? "is-good" : "is-bad"}>{x.text}</li>)}</ul>
          </section>
        ) : null}
      </div>
    </div>
  );
}
