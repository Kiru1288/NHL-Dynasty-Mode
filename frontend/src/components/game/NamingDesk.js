import React from "react";

/* GM Office, "Arena name": sell the name on the building (backend: services/naming_rights.py). */

const WORDS = { safe: "Your fans will not mind", loud: "Your fans will hate it", proud: "Your fans will love it" };

export default function NamingDesk({ data, act, reload }) {
  const d = data.naming;
  const go = async (body) => { const r = await act({ action: "naming", ...body }); if (r?.ok) reload(); };
  const years = (n) => `${n} ${n === 1 ? "year" : "years"}`;
  return (
    <div className="agt nam">
      <section className="nam-sign"><small>{d.deal ? "Named by a sponsor" : "Your building"}</small><h2>{d.name}</h2>
        <p>{d.deal ? `$${d.deal.money}M a year. ${d.deal.left ? `${years(d.deal.left)} left after this one.` : "This is the last year."}` : "Nobody pays for this name yet."}</p></section>
      {d.deal ? (
        <section className="agt-one nam-now">
          <p>{d.deal.left ? <>Ending it early costs <b>${d.deal.money}M</b>. Your building fund has <b>${d.fund}M</b>.</> : "You can take the sign down for free."} Without a sponsor it is called {d.old}.</p>
          <button type="button" className="gmo-btn" disabled={d.deal.left > 0 && d.fund < d.deal.money} onClick={() => go({ do: "leave" })}>Take the sign down</button>
        </section>
      ) : (
        <section className="agt-one">
          <h2>{d.offers.length ? "Who gets the sign?" : "No offers yet"}</h2>
          <p>{d.offers.length ? "The money goes into your building fund every year. You will see and hear the name in every live home game." : "Companies call when camp opens."}</p>
          <div className="nam-offers">{d.offers.map((o) => (
            <article key={o.id}>
              <h3>{o.name}</h3>
              <strong>${o.money}M <small>a year for {years(o.years)}</small></strong>
              <p>{WORDS[o.kind]}.{o.shaky ? " This company may go broke." : ""}</p>
              <button type="button" className="gmo-btn gmo-btn--go" onClick={() => go({ do: "sign", id: o.id })}>Sign</button>
            </article>))}
          </div>
        </section>
      )}
      {d.past.length ? <section className="agt-one"><h2>Old names</h2><ul className="nam-past">{d.past.map((p) => <li key={p.name + p.from}><b>{p.name}</b><span>{p.from === p.to ? p.from : `${p.from} to ${p.to}`}</span><span>{p.why}</span></li>)}</ul></section> : null}
    </div>
  );
}
