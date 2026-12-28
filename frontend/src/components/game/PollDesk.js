import React from "react";

/* GM Office, "Players' poll": what the league's players secretly think of your club, and what you do with it (backend: services/player_poll.py). */

const nth = (n) => `${n}${n % 100 >= 10 && n % 100 <= 20 ? "th" : { 1: "st", 2: "nd", 3: "rd" }[n % 10] || "th"}`;
const GO = { box: "Open box office", building: "Open facilities", coaches: "Open coaches", agents: "Open agents" };

function Rank({ c, open }) {
  const tone = c.rank <= 10 ? "is-good" : c.rank > c.of - 10 ? "is-bad" : "";
  const moved = c.was ? c.was - c.rank : 0;
  return (
    <li className={tone}>
      <b>{nth(c.rank)}</b>
      <h3>{c.title}</h3>
      <p>{c.why}</p>
      {moved ? <p className="pll-move">{moved > 0 ? "Up" : "Down"} {Math.abs(moved)} since last year</p> : null}
      {c.rank > 10 ? <><p><strong>Climb:</strong> {c.fix}</p><button type="button" className="gmo-btn" onClick={() => open(c.tab)}>{GO[c.tab]}</button></> : <p>Voted first: {c.top[0]}</p>}
    </li>
  );
}

function Choice({ title, does, onClick, main }) {
  return <li><button type="button" className={`gmo-btn${main ? " gmo-btn--go" : ""}`} onClick={onClick}>{title}</button><p>{does}</p></li>;
}

export default function PollDesk({ data, act, reload, Face, open }) {
  const d = data.poll;
  const go = async (about, what) => { const r = await act({ action: "poll", about, what }); if (r?.ok) reload(); };
  const log = d.log.length ? (
    <section className="agt-one">
      <h2>What came of it</h2>
      <ul className="bld-log">{d.log.map((x, i) => <li key={i} className={x.good === true ? "is-good" : x.good === false ? "is-bad" : ""}><b>{x.season}</b><span>{x.text}</span></li>)}</ul>
    </section>) : null;
  if (!d.out) {
    return (
      <div className="agt lst pll">
        <section className="agt-one">
          <h2>{d.days ? `The players vote in ${d.days} days` : "The players vote in late January"}</h2>
          <p>Every player in the league answers in secret: the best, the most overrated, and which clubs he would like to play for. Good ranks bring free agents to you for a year. Bad ones send them away.</p>
        </section>
        {log}
      </div>);
  }
  const o = d.over;
  const w = d.wall;
  return (
    <div className="agt lst pll">
      {o ? (
        <section className="agt-one lst-man is-here">
          <header><Face p={o} size="lg" /><div><h2>{o.name}: overrated</h2><p>{o.votes} per cent of the league voted for him. {d.days} days to react.</p></div></header>
          <ul className="lst-acts">
            <Choice main title="Defend him in the press" onClick={() => go("over", "defend")} does={`He is happier. If he scores more in his next ${o.watch} games, the fans love you both. If not, they laugh.`} />
            <Choice title="Let it sting" onClick={() => go("over", "sting")} does={`${o.odds}% chance: he plays much better for ${o.watch} games (+3). Otherwise he sulks.`} />
          </ul>
        </section>) : null}
      {w ? (
        <section className="agt-one">
          <h2>What hangs on the dressing-room wall?</h2>
          <ul className="lst-acts">
            <Choice title={`The best: ${nth(w.best.rank)}`} onClick={() => go("wall", "best")} does={`"${w.best.title}". Everybody is a little happier.`} />
            <Choice title={`The worst: ${nth(w.worst.rank)}`} onClick={() => go("wall", "worst")} does={`"${w.worst.title}". ${w.odds}% chance: the whole team plays better for 6 games (+1). Otherwise the room is angry with you.`} />
            <Choice title="Nothing" onClick={() => go("wall", "none")} does="It is only a poll." />
          </ul>
        </section>) : null}
      <section className="agt-one">
        <h2>What they think of your club</h2>
        <p><b className={d.fa > 0 ? "pll-up" : d.fa < 0 ? "pll-down" : ""}>{d.fa > 0 ? `Free agents like you more (+${d.fa} interest).` : d.fa < 0 ? `Free agents like you less (${d.fa} interest).` : "Free agents do not care either way."}</b> It counts until the next poll.</p>
        <ul className="pll-ranks">{d.clubs.map((c) => <Rank key={c.key} c={c} open={open} />)}</ul>
      </section>
      <section className="agt-one">
        <h2>What they think of each other</h2>
        <div className="pll-men">
          {d.men.map((q) => (
            <div key={q.key}>
              <h3>{q.title}</h3>
              <ol>{q.rows.map((m) => <li key={m.pid} className={m.mine ? "is-here" : ""}><Face p={m} /><span><b>{m.name}</b>{m.mine ? "Your player" : m.club}</span><i>{m.votes}%</i></li>)}</ol>
              {!q.rows.length ? <p>Nobody stood out.</p> : null}
            </div>))}
        </div>
      </section>
      {log}
    </div>
  );
}
