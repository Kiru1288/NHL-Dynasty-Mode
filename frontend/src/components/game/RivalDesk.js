import React, { useState } from "react";
import { TeamLogoMark } from "../../screens/statsCentral/cells";

/* GM Office, "Your rival": one GM, a running score and bets with draft picks (backend: services/rival_gm.py). */

const NTH = { 1: "1st", 2: "2nd", 3: "3rd", 4: "4th", 5: "5th", 6: "6th", 7: "7th" };
const team = (c) => ({ team_id: c.id, id: c.id, abbreviation: c.abbr, abbr: c.abbr, name: c.name });
const rec = (c) => `${c.w}-${c.l}-${c.otl}`;

function Stake({ his, mine, gm }) {
  return (
    <div className="riv-stake">
      <span className="is-win">You win<b>his {NTH[his]} round pick</b></span>
      <span className="is-lose">{gm} wins<b>your {NTH[mine]} round pick</b></span>
    </div>
  );
}

function Bet({ b, gm, send }) {
  const [i, setI] = useState(0);
  const d = b.deals[Math.min(i, b.deals.length - 1)];
  return (
    <div className="riv-bet">
      <header><h3>{b.name}</h3>{b.p != null ? <strong>{b.p}%<small>your chance</small></strong> : null}</header>
      {b.text ? <p>{b.text}.</p> : null}
      {d ? (
        <>
          {b.deals.length > 1 ? <div className="riv-size" role="group" aria-label="Which pick do you want?">{b.deals.map((x, n) => <button key={x.his_round} type="button" aria-pressed={x === d} className={x === d ? "is-on" : ""} onClick={() => setI(n)}>{NTH[x.his_round]}</button>)}</div> : null}
          <Stake his={d.his_round} mine={d.my_round} gm={gm} />
          <button type="button" className="gmo-btn gmo-btn--go" onClick={() => send({ do: "bet", kind: b.kind, round: d.his_round })}>Bet</button>
        </>
      ) : <p className="riv-why">{b.why}</p>}
    </div>
  );
}

export default function RivalDesk({ data, act, reload }) {
  const d = data.rival;
  const send = async (body) => { const r = await act({ action: "rival", ...body }); if (r?.ok) reload(); };
  if (d.none) return <div className="agt"><section className="agt-ask"><h2>No rival yet</h2><p>You get one when you run a club.</p></section></div>;
  const lead = d.you - d.him;
  return (
    <div className="agt riv">
      <section className="riv-top">
        <div className="riv-side"><TeamLogoMark team={team(d.mine)} size="table" /><div><b>You</b><span>{d.mine.name}, {rec(d.mine)}</span></div></div>
        <div className="riv-score"><strong className={lead > 0 ? "is-up" : ""}>{d.you}</strong><i>to</i><strong className={lead < 0 ? "is-up" : ""}>{d.him}</strong><span>since {d.since}</span></div>
        <div className="riv-side is-his"><TeamLogoMark team={team(d.his)} size="table" /><div><b>{d.gm}</b><span>{d.his.name}, {rec(d.his)}</span></div></div>
      </section>
      <p className="riv-stakes">This season it is <b>{d.part[0]} to {d.part[1]}</b>. Win the season score and your owner trusts you 3 points more. Lose it and he trusts you 3 less.</p>
      {d.offer ? (
        <section className="agt-ask riv-offer">
          <div><h2>{d.gm} wants a bet</h2><p>{d.offer.text}. Your chance: <b>{d.offer.p}%</b>. The offer stands for {d.offer.days} more days.</p></div>
          <Stake his={d.offer.his_round} mine={d.offer.my_round} gm="He" />
          <div className="riv-answer"><button type="button" className="gmo-btn gmo-btn--go" onClick={() => send({ do: "yes" })}>Take the bet</button><button type="button" className="gmo-btn" onClick={() => send({ do: "no" })}>No</button></div>
        </section>
      ) : null}
      {d.open.length ? (
        <section className="agt-one">
          <h2>Running bets</h2>
          <ul className="riv-open">{d.open.map((b) => <li key={b.name}><div><b>{b.text}</b><span>{b.now || `Your chance was ${b.p}%`}</span></div><Stake his={b.his_round} mine={b.my_round} gm="He" /></li>)}</ul>
        </section>
      ) : null}
      <section className="agt-one">
        <h2>Bet against him</h2>
        <div className="riv-bets">{d.bets.map((b) => <Bet key={b.kind} b={b} gm="He" send={send} />)}</div>
      </section>
      <div className="riv-two">
        <section className="agt-one">
          <h2>How the score moved</h2>
          {d.log.length ? <ul className="riv-log">{d.log.map((x, i) => <li key={i} className={x.me ? "is-me" : "is-him"}><strong>+{x.n}</strong><span>{x.text}</span></li>)}</ul> : <p>Nothing yet. The first game between you two counts.</p>}
        </section>
        <section className="agt-one">
          <h2>What counts</h2>
          <ul className="riv-worth">
            {[["Beat him in a game", d.worth.win], ["Win a bet", d.worth.bet], ["Finish higher", d.worth.higher], ["Go further in the playoffs", d.worth.deeper], ["Win the Cup", d.worth.cup]].map(([t, n]) => <li key={t}>{t}<b>+{n}</b></li>)}
          </ul>
          {d.done.length ? <><h3>Old bets</h3><ul className="riv-done">{d.done.map((b, i) => <li key={i} className={`is-${b.state}`}><b>{b.state === "won" ? "Won" : b.state === "lost" ? "Lost" : "Off"}</b><span>{b.how} {b.paid}</span></li>)}</ul></> : null}
          {d.past.length ? <><h3>Old rivals</h3><ul className="riv-done">{d.past.map((r, i) => <li key={i} className={r.you >= r.him ? "is-won" : "is-lost"}><b>{r.you}-{r.him}</b><span>{r.gm}, {r.club}, {r.from} to {r.to}. {r.why === "fired" ? "He was fired." : "You moved clubs."}</span></li>)}</ul></> : null}
        </section>
      </div>
    </div>
  );
}
