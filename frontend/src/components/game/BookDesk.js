import React from "react";

/* GM Office, "The book on you": how well the league has read your team, and which trading habits the other GMs know (backend: services/the_book.py). */

function Meter({ read, avg, tone }) {
  return (
    <div className={`bok-meter is-${tone}`} role="img" aria-label={`Read ${read} of 100, the average club ${avg}`}>
      <i style={{ width: `${read}%` }} /><span style={{ left: `${avg}%` }} />
    </div>);
}
const tone = (r) => (r.bad ? "bad" : r.good ? "good" : "even");

export default function BookDesk({ data, act, reload }) {
  const { looks, habits, trades, story, can_plant: canPlant, next, playing, games } = data.book;
  const go = async (body) => { const r = await act({ action: "book", ...body }); if (r?.ok) reload(); };
  return (
    <div className="agt bok">
      <section className="agt-one">
        <h2>How well they read your team</h2>
        <p>{playing && games ? "They learn what you play a lot, and faster when other clubs play it too. The black line is the average club: stay left of it." : "It starts with the first game of the season."}</p>
        <div className="bok-looks">{looks.map((r) => (
          <article key={r.key} className={`bok-look is-${tone(r)}`}>
            <header><h3>{r.name}</h3><strong>{r.read}<small>%</small></strong></header>
            <Meter read={r.read} avg={r.avg} tone={tone(r)} />
            <b className="bok-effect">{r.effect}</b>
            <p>{r.runs.join(" · ")}</p>
            {r.alt && playing ? (
              <button type="button" className="gmo-btn" onClick={() => go({ do: "change", look: r.key, opt: r.alt.opt })}>
                <b>{r.runs.length > 1 ? `${r.alt.cat_name}: ` : ""}Switch to {r.alt.name}</b>
                <small>They read {r.alt.after}%. Fit {r.alt.fit}, now {r.alt.now}. {r.alt.others ? `${r.alt.others} clubs play it.` : "Nobody plays it."}</small>
              </button>) : null}
          </article>))}</div>
      </section>
      {next ? (
        <section className="agt-one">
          <h2>{next.in ? `Next: ${next.name}` : `Tonight: ${next.name}`}</h2>
          <p>The same rule holds for them.</p>
          <ul className="bok-next">{next.looks.map((r) => (
            <li key={r.key}><b>{r.name}</b><Meter read={r.read} avg={r.avg} tone={r.bad ? "good" : r.good ? "bad" : "even"} /><span>{r.read}%</span></li>))}</ul>
        </section>) : null}
      <section className="agt-one">
        <h2>What the other GMs say about you</h2>
        <p>{habits.length ? "A deal that feeds a habit has to be better before they say yes. Trade differently and they forget it."
          : trades < 4 ? "They need to see four trades before they talk. Give them nothing to say." : "Nobody has found a habit in your trades. Keep it that way."}</p>
        {story ? <p className={`bok-story is-${story.worked ? "good" : "bad"}`}>{story.worked ? (story.days ? `Your story works for ${story.days} more days.` : "Your story has worn off.") : "They know you planted a story. It made that habit worse."}</p> : null}
        <ul className="bok-habits">{habits.map((h) => (
          <li key={h.key} className={h.hidden ? "is-off" : ""}>
            <div><b>{h.title}</b><p>{h.hidden ? "Nobody believes this right now." : `${h.text} Seen in ${h.n} of your last ${h.of} trades.`}</p></div>
            <strong>{h.power >= 70 ? "Strong" : h.power >= 40 ? "Clear" : "Weak"}</strong>
            {canPlant ? <button type="button" className="gmo-btn" onClick={() => go({ do: "plant", habit: h.key })}><b>Plant a story</b><small>Hides it for 45 days. Fails 1 time in 3.</small></button> : null}
          </li>))}</ul>
      </section>
    </div>
  );
}
