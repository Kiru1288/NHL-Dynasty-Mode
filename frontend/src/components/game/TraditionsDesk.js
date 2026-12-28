import React, { useState } from "react";

/* GM Office, "Traditions": what the fans do at every home game (backend: services/traditions.py). */

const money = (v) => `$${Number(v).toFixed(1)}M`;
const signed = (v) => `${v > 0 ? "+" : ""}${v}`;
const grip = (n) => n >= 80 ? "The whole building does it" : n >= 50 ? "Most fans do it" : n >= 25 ? "Many fans do it" : "A few sections do it";

function Row({ r, d, send }) {
  const [sure, setSure] = useState(false);
  return (
    <li className="tra-row">
      <div className="tra-main">
        <h3>{r.name}</h3>
        <p>{r.text}</p>
        {r.chant && r.chant !== r.name ? <p className="tra-chant">“{r.chant}”</p> : null}
      </div>
      <div className="tra-grip"><strong>{r.grip}<small>of 100</small></strong><span className="tra-bar"><i style={{ width: `${r.grip}%` }} /></span><span>{grip(r.grip)}</span></div>
      <div className="tra-do">
        <button type="button" aria-pressed={r.back} className={`gmo-btn${r.back ? "" : " gmo-btn--go"}`} onClick={() => send({ do: "back", key: r.key })}>{r.back ? "Stop paying" : `Back it: ${money(d.cost.back)}`}</button>
        <button type="button" className="gmo-btn" onClick={() => (sure ? send({ do: "stop", key: r.key }) : setSure(true))}>{sure ? "Yes, stop it" : "Stop it"}</button>
        {r.back ? <small>You back it. It grows faster.</small> : null}
        {r.fine ? <small>The league fines you {money(d.cost.fine)} a season for it.</small> : null}
      </div>
    </li>
  );
}

export default function TraditionsDesk({ data, act, reload }) {
  const d = data.tradition;
  const [words, setWords] = useState("");
  const send = async (body) => { const r = await act({ action: "tradition", ...body }); if (r?.ok) { setWords(""); reload(); } };
  const full = d.mine.length >= d.most;
  return (
    <div className="agt tra">
      <section className="tra-top">
        <strong>{signed(d.wins)}<small>{Math.abs(d.wins) === 1 ? "win" : "wins"} a season from your fans</small></strong>
        <p>{d.wins >= 0 ? "Your building is harder to play in than the average one." : "Most buildings are harder to play in than yours."} It ranks <b>{d.rank} of {d.clubs}</b>. The best you can reach is <b>{signed(d.best)}</b>. Home wins make a tradition grow. Home losses and summers make it fade.</p>
      </section>
      {d.idea ? (
        <section className="agt-ask tra-idea">
          <div><h2>The fans started something: {d.idea.name}</h2><p>{d.idea.text}</p>{d.idea.chant ? <p className="tra-chant">“{d.idea.chant}”</p> : null}{d.idea.fine ? <p>The league will fine you {money(d.cost.fine)} a season for it.</p> : null}{full ? <p><b>You already have {d.most}. Stop one first to keep it.</b></p> : null}</div>
          <div className="tra-do"><button type="button" className="gmo-btn gmo-btn--go" disabled={full} onClick={() => send({ do: "keep" })}>Keep it</button><button type="button" className="gmo-btn" onClick={() => send({ do: "refuse" })}>Stop it</button></div>
        </section>
      ) : null}
      <section className="agt-one">
        <h2>Your traditions: {d.mine.length} of {d.most}</h2>
        {d.mine.length ? <ul className="tra-list">{d.mine.map((r) => <Row key={r.key} r={r} d={d} send={send} />)}</ul> : <p>None yet. A hat trick, a shutout, a comeback or a long home streak can start one. You can also write a chant yourself.</p>}
      </section>
      <div className="tra-two">
        <section className="agt-one">
          <h2>Write a chant</h2>
          <p>The fans sing it in your live games. It starts small.</p>
          <form className="tra-write" onSubmit={(e) => { e.preventDefault(); send({ do: "write", words }); }}>
            <input aria-label="Your chant" maxLength={28} value={words} placeholder="Up to 28 letters" disabled={!d.can_write} onChange={(e) => setWords(e.target.value)} />
            <button type="submit" className="gmo-btn gmo-btn--go" disabled={!d.can_write || words.trim().length < 3 || d.fund < d.cost.write}>{d.can_write ? `Teach it: ${money(d.cost.write)}` : full ? "No room" : "Next season"}</button>
          </form>
          <p>Your building fund has {money(d.fund)}.</p>
        </section>
        <section className="agt-one">
          <h2>The hardest buildings</h2>
          <ul className="tra-list">{d.top.map((t) => <li key={t.club} className={`tra-club${t.me ? " is-me" : ""}`}><span><b>{t.club}</b>{t.name}</span><strong>{t.grip}</strong></li>)}</ul>
        </section>
      </div>
    </div>
  );
}
