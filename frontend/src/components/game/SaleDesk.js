import React from "react";
import { TeamLogoMark } from "../../screens/statsCentral/cells";

/* GM Office, "Who owns the club": the owner you have, and the sale of the club when it comes (backend: services/club_sale.py). */

const LABEL = { spend: "Money", patience: "Patience", meddle: "Hockey" };
const bn = (v) => `$${Number(v).toFixed(2)} billion`;
const days = (n) => `${n} day${n === 1 ? "" : "s"}`;

export default function SaleDesk({ data, act, reload }) {
  const d = data.sale;
  const go = async (body) => { const r = await act({ action: "sale", ...body }); if (r?.ok) reload(); };
  const last = !d.open && d.bidders ? d.bidders[d.winner] : null;
  return (
    <div className="agt sal">
      {d.open ? (
        <>
          <section className="agt-one sal-top">
            <div><h2>Your club is for sale</h2>
              <p>One of these three will be your boss. <b>One of them is not telling the truth</b> about money, patience or hockey.</p></div>
            <strong>{d.left ? `${days(d.left)} left` : "Today"}</strong>
          </section>
          <div className="sal-men">{d.bidders.map((b) => (
            <article key={b.i} className={`agt-one sal-man${d.backed === b.i ? " is-mine" : ""}`}>
              <header><h3>{b.name}</h3><p>{b.who}</p></header>
              <blockquote>{b.line}</blockquote>
              <dl>{Object.keys(LABEL).map((k) => (
                <div key={k} className={b.lied.includes(k) ? "is-lie" : b.met ? "is-true" : ""}><dt>{LABEL[k]}</dt><dd>{b.lied.includes(k) ? <><s>{b.says[k]}</s>{b.truth[k]}</> : b.says[k]}</dd></div>))}
                <div><dt>Plan</dt><dd>{b.plan}</dd></div></dl>
              {b.met ? <p className={`sal-word${b.lied.length ? " is-lie" : ""}`}>{b.lied.length ? "One thing was a lie" : "Every word is true"}</p>
                : <button type="button" className="gmo-btn" disabled={!d.meetings} onClick={() => go({ do: "meet", i: b.i })}>{d.meetings ? "Meet for dinner" : "No time to meet"}</button>}
              <footer><span>Offers {bn(b.bid)}</span><b>{b.chance}% to win</b></footer>
              {d.backed === null ? <button type="button" className="gmo-btn gmo-btn--go" onClick={() => go({ do: "back", i: b.i })}>Back this one</button> : d.backed === b.i ? <strong className="sal-pick">You back this one</strong> : null}
            </article>))}</div>
          <section className="agt-one sal-rules">
            <h2>What it does to you</h2>
            <ul>
              <li><b>The one you back wins</b>Two more years on your contract, and an owner who trusts you.</li>
              <li><b>Somebody else wins</b>The new owner remembers it. Your contract ends after this season unless you earn a new one.</li>
              <li><b>You back nobody</b>You start fresh with whoever wins.</li>
            </ul>
          </section>
        </>) : (
        <section className="agt-one">
          <h2>{d.owner.name}</h2>
          <p>{last ? `Bought the club for ${bn(last.bid)}.` : "They have owned the club since before you came."} Trust in you: <b>{d.trust}</b> of 100.</p>
          <ul className="sal-traits">{d.owner.traits.map((t) => <li key={t}>{t}</li>)}</ul>
          {d.plan ? <p className={`sal-plan${d.plan.over === true ? " is-good" : d.plan.over === false ? " is-bad" : ""}`}><b>The plan: {d.plan.text} by {d.plan.by}.</b> {d.plan.over === true ? "You did it." : d.plan.over === false ? "It did not work out." : d.plan.best ? `Best so far: ${d.plan.best.toLowerCase()}.` : "It has just begun."}</p> : null}
        </section>)}
      <section className="agt-one">
        <h2>Clubs sold around the league</h2>
        {d.news.length ? <ul className="sal-news">{d.news.map((n, i) => (
          <li key={i}><TeamLogoMark team={{ team_id: n.team_id, id: n.team_id, abbreviation: n.abbr, abbr: n.abbr, name: n.club }} size="table" /><span><b>{n.club}</b>{n.name}, {n.who.toLowerCase()}</span><strong>{bn(n.bid)}</strong><small>{n.season}</small></li>))}</ul>
          : <p>None yet. When a club is sold, it may spend more or less from then on.</p>}
      </section>
    </div>
  );
}
