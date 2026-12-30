import React, { useState } from "react";
import ChallengeRun from "../setup/ChallengeRun";

/* GM Office, "Your job": the owner's trust, this season's goal, and what happens when it runs out. */

const signed = (v) => `${v > 0 ? "+" : ""}${Number(v).toFixed(0)}`;

function Offer({ o, onTake, sure, setSure }) {
  return (
    <article className="job-offer">
      <header>
        <small>{o.abbr}</small>
        <h3>{o.club}</h3>
        <p>{o.expansion ? "New club. You would be the first GM" : `${o.record}, ${o.pts} points${o.result ? `. ${o.result}` : ""}`}</p>
      </header>
      <dl>
        <div className="is-big"><dt>The owner wants</dt><dd>{o.ask}</dd></div>
        {o.expansion ? <div className="is-big"><dt>The team</dt><dd>You pick one player from every other club</dd></div> : (
          <>
            <div><dt>Best player</dt><dd>{o.star ? `${o.star.name}, ${o.star.ovr}` : "None"}</dd></div>
            <div><dt>Best kid</dt><dd>{o.kid ? `${o.kid.name}, ${o.kid.pot} potential` : "None"}</dd></div>
            <div><dt>Cap room</dt><dd>${Number(o.space).toFixed(1)}M</dd></div>
          </>
        )}
        <div><dt>Owner</dt><dd>{o.owner.traits.slice(0, 3).join(". ")}</dd></div>
        <div><dt>Contract</dt><dd>{o.years} years, starts at {o.start_trust} trust</dd></div>
      </dl>
      {sure === o.team_id ? (
        <button type="button" className="gmo-btn gmo-btn--go" onClick={() => onTake(o.team_id)}>Yes, take over the {o.abbr}</button>
      ) : <button type="button" className="gmo-btn gmo-btn--go" onClick={() => setSure(o.team_id)}>Take this job</button>}
    </article>
  );
}

function ChallengeCard({ c }) {
  if (!c) return null;
  const word = { on: `Season ${c.season} of ${c.of}`, won: `${c.medal} medal`, lost: "Over" }[c.status];
  return (
    <section className={`chl is-${c.status}${c.medal ? ` is-${c.medal}` : ""}`}>
      <div className="chl-main">
        <small>Challenge: {c.title}</small>
        <h2>{c.status === "on" ? c.goal : c.status === "won" ? "You did it" : "Challenge over"}</h2>
        {c.why ? <p>{c.why} The house rules are off.</p> : null}
        {c.rules.length ? <ul>{c.rules.map((r) => <li key={r}>{r}</li>)}</ul> : null}
        <ChallengeRun className="gmo-btn gmo-btn--go chw-open" always />
        {c.limit ? <p>Payroll now: <b>${c.pay.toFixed(1)}M</b> of ${c.limit.toFixed(1)}M.</p> : null}
        {c.notes.length ? <details><summary>What changed at the start</summary><ul>{c.notes.map((n) => <li key={n}>{n}</li>)}</ul></details> : null}
      </div>
      <div className="chl-side">
        <strong>{word}</strong>
        {c.status === "on" ? <dl>{c.medals.map((m) => <div key={m.medal} className={`is-${m.medal}`}><dt>{m.medal}</dt><dd>{m.text}</dd></div>)}</dl> : null}
        {c.log.length ? <ol>{c.log.map((r) => <li key={r.season}><b>{r.label}</b> {r.text}</li>)}</ol> : null}
      </div>
    </section>
  );
}

export default function JobDesk({ data, act, reload }) {
  const { job: j, career: c } = data;
  const [sure, setSure] = useState("");
  const send = async (body) => { const r = await act({ action: "job", ...body }); if (r?.ok) reload(); return r; };
  const take = async (id) => {
    const r = await act({ action: "job", do: "take", team_id: id });
    if (r?.moved) window.location.reload(); // every screen belongs to the new club now
  };

  if (j.status === "fired") {
    return (
      <div className="job">
        <ChallengeCard c={data.challenge} />
        <section className="job-out">
          <small>{j.club}</small>
          <h2>{j.fired?.own_choice ? "You are free to move" : "You have been let go"}</h2>
          <p>{j.fired?.why} Pick your next club. The league carries on as it is, and your old team stays in it.</p>
          {j.can_plead ? <button type="button" className="gmo-btn" onClick={() => send({ do: "plea" })}>Ask for one last year</button> : null}
        </section>
        <div className="job-offers">{j.offers.map((o) => <Offer key={o.team_id} o={o} onTake={take} sure={sure} setSure={setSure} />)}</div>
        <Career c={c} />
      </div>
    );
  }

  const g = j.goal;
  return (
    <div className="job">
      <ChallengeCard c={data.challenge} />
      {j.deal ? (
        <section className="job-out is-good">
          <small>Your contract is up</small>
          <h2>{j.deal} more years</h2>
          <p>{j.owner.name} wants you to stay. Turn it down and other clubs can call.</p>
          <div className="job-row">
            <button type="button" className="gmo-btn gmo-btn--go" onClick={() => send({ do: "renew", yes: true })}>Sign for {j.deal} years</button>
            <button type="button" className="gmo-btn" onClick={() => send({ do: "renew", yes: false })}>Turn it down</button>
          </div>
        </section>
      ) : null}
      {j.ultimatum ? (
        <section className="job-out">
          <small>Last warning</small>
          <h2>Win {j.ultimatum.wins} of {j.ultimatum.games}</h2>
          <p>{j.ultimatum.won} won, {j.ultimatum.played - j.ultimatum.won} lost so far. Fall short and you are out.</p>
        </section>
      ) : null}

      <section className="job-top">
        <div className={`job-trust is-${j.tone}`}>
          <small>Owner's trust</small>
          <strong>{j.trust}</strong>
          <h2>{j.word}</h2>
          <div className="job-bar" role="img" aria-label={`Trust ${j.trust} of 100. Below 20 you are fired`}>
            <i style={{ width: `${j.trust}%` }} /><b style={{ left: "20%" }} />
          </div>
          <p><b>Below 20</b> at the end of a season, you are fired. {j.years > 0 ? `${j.years} year${j.years === 1 ? "" : "s"} left on your contract.` : ""}</p>
        </div>
        <div className="job-goal">
          <small>{g ? `The goal for ${g.season}` : "Next season"}</small>
          <h2>{g ? g.text : "The new goal comes when camp opens"}</h2>
          {g && g.pace != null && g.need ? (
            <p className={g.on_track ? "is-ok" : g.on_track === false ? "is-behind" : ""}>
              <b>{g.pace}</b> point pace. {g.need} keeps you on track.{g.on_track === false ? " You are behind." : ""}
            </p>
          ) : null}
          {j.wish ? <p className="job-wish"><i className={g?.gp ? (j.wish.met ? "is-met" : "") : "is-open"}>{j.wish.met ? "✓" : "–"}</i><span><b>Also: {j.wish.text}</b>{j.wish.note}</span></p> : null}
          {j.choices.length ? (
            <div className="job-pick">
              <h3>What do you promise?</h3>
              {j.choices.map((x) => (
                <button type="button" key={x.kind} className={`is-${x.kind}`} onClick={() => send({ do: "promise", kind: x.kind })}>
                  <b>{x.kind === "agree" ? "Agree" : x.kind === "more" ? "Promise more" : "Promise less"}</b>
                  <span>{x.text}</span><em>{x.note}</em>
                </button>
              ))}
            </div>
          ) : null}
        </div>
      </section>

      {j.call ? (
        <section className="job-call">
          <h3>Another club is calling</h3>
          <Offer o={j.call} onTake={take} sure={sure} setSure={setSure} />
          <button type="button" className="gmo-btn" onClick={() => send({ do: "decline_call" })}>Stay where you are</button>
        </section>
      ) : null}

      <div className="job-grid">
        {j.review || j.why.length ? <section className="is-wide">
          <h3>{j.review ? `Review of ${j.review.label}` : "What moved the trust"}</h3>
          {j.review ? (
            <>
              <p className="job-res"><b>{j.review.record}</b>{j.review.result}. Trust went from {j.review.before} to {j.review.after}.</p>
              <ul>{j.review.rows.map((r) => (
                <li key={r.text}><i className={r.met ? "is-met" : ""}>{r.met ? "✓" : "✕"}</i><span><b>{r.text}</b>{r.note}</span><em className={r.delta >= 0 ? "gmo-good" : "gmo-bad"}>{signed(r.delta)}</em></li>
              ))}</ul>
            </>
          ) : (
            <ul>{j.why.map((r) => <li key={r.text + r.day}><span><b>{r.text}</b></span><em className={r.delta >= 0 ? "gmo-good" : "gmo-bad"}>{signed(r.delta)}</em></li>)}</ul>
          )}
        </section> : null}
        <section>
          <h3>{j.owner.name}</h3>
          <ul className="job-traits">{j.owner.traits.map((t) => <li key={t}>{t}</li>)}</ul>
        </section>
        <section>
          <h3>What trust gives you</h3>
          <ul className="job-traits">{j.perks.map((p) => <li key={p.text} className={p.on ? "is-on" : ""}>{p.text}{p.at ? ` (at ${p.at})` : ""}</li>)}</ul>
          <label className="job-safe">
            <input type="checkbox" checked={!j.safe} onChange={(e) => send({ do: "safe", on: !e.target.checked })} />
            <span>The owner can fire me</span>
          </label>
        </section>
      </div>
      <Career c={c} />
    </div>
  );
}

function Career({ c }) {
  return (
    <section className="job-career">
      <header><h3>Your career</h3><p><b>{c.reputation}</b> reputation. A better name brings better offers.</p></header>
      {c.stints.map((x) => (
        <article key={`${x.team_id}-${x.from}`}>
          <h4>{x.club}</h4>
          {x.seasons.length ? <p>{x.w}-{x.l}-{x.otl}. {x.playoffs} playoff{x.playoffs === 1 ? "" : "s"}, {x.cups} Cup{x.cups === 1 ? "" : "s"}{x.left ? `. ${x.left}` : ""}</p> : null}
          {x.seasons.length ? (
            <table>
              <thead><tr><th>Season</th><th>Record</th><th>How it ended</th><th>The goal</th></tr></thead>
              <tbody>{[...x.seasons].reverse().map((y) => (
                <tr key={y.season}><td>{y.label}</td><td>{y.record}</td><td>{y.result}</td><td className={y.met ? "gmo-good" : "gmo-bad"}>{y.met ? "Met" : "Missed"}: {y.goal}</td></tr>
              ))}</tbody>
            </table>
          ) : <p className="job-none">No full season here yet.</p>}
        </article>
      ))}
    </section>
  );
}
