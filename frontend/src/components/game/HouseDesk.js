import React, { useEffect, useMemo, useState } from "react";

/* GM Office, "House rules": eight rules on or off, who likes and hates each, and the man who just broke one (backend: services/house_rules.py). */

const last = (n) => String(n || "").split(" ").slice(-1)[0];

function Men({ ids, all, Face, word }) {
  if (!ids.length) return <div className={`hou-men is-${word}`}><b>0 {word} it</b></div>;
  return (
    <div className={`hou-men is-${word}`}>
      <b>{ids.length} {word} it</b>
      <ul>{ids.slice(0, 4).map((id) => <li key={id}><Face p={all[id]} size="sm" /><span>{last(all[id].name)}</span></li>)}</ul>
      {ids.length > 4 ? <em>+{ids.length - 4}</em> : null}
    </div>
  );
}

export default function HouseDesk({ data, act, reload, Face }) {
  const d = data.house;
  const now = useMemo(() => d.rules.filter((r) => r.on).map((r) => r.key).join(), [d]);
  const [pick, setPick] = useState(now);
  useEffect(() => setPick(now), [now]);
  const on = pick ? pick.split(",") : [];
  const go = async (body) => { const r = await act({ action: "house", ...body }); if (r?.ok) reload(); };
  const flip = (k) => setPick(d.rules.map((r) => r.key).filter((x) => (x === k ? !on.includes(x) : on.includes(x))).join());
  const mood = (keys, id) => keys.reduce((n, k) => { const r = d.rules.find((x) => x.key === k); return n + (r.likes.includes(id) ? 1 : 0) - (r.hates.includes(id) ? 1 : 0); }, 0);
  const was = now ? now.split(",") : [];
  const ids = Object.keys(d.players);
  const up = ids.filter((id) => mood(on, id) > mood(was, id)).length;
  const down = ids.filter((id) => mood(on, id) < mood(was, id)).length;
  const o = d.open;
  return (
    <div className="agt hou">
      {o ? (
        <section className="agt-one hou-case">
          <Face p={d.players[o.pid] || { name: o.name }} size="lg" />
          <div><h2>{o.name} broke a house rule</h2><p>{o.text}</p><p><b>{{ 3: "He is one of your best players.", 2: "He plays every night.", 1: "He is at the bottom of the line-up." }[o.tier]}</b> {o.past}</p></div>
          <ul>{o.acts.map((a) => (
            <li key={a.key}>
              <button type="button" className={`gmo-btn${a.key === "sit" ? " gmo-btn--go" : ""}`} onClick={() => go({ do: "answer", what: a.key })}>{a.label}</button>
              <p><b className={a.respect < 0 ? "is-bad" : "is-good"}>Respect {a.respect > 0 ? "+" : ""}{a.respect}</b>{a.him}.</p>
              {a.unfair ? <p className="hou-unfair">{a.unfair}</p> : null}
            </li>))}</ul>
          <small>{o.left ? `The coach fines him if you say nothing for ${o.left} more day${o.left === 1 ? "" : "s"}.` : "The coach fines him today if you say nothing."}</small>
        </section>) : null}
      <section className="agt-one hou-bar">
        <div><h2>House rules</h2><p>Free agents ask about these before they sign.</p></div>
        <div className="hou-respect"><span>Respect for the rules</span><i><b style={{ width: `${d.respect}%` }} /></i><strong>{d.respect}</strong></div>
      </section>
      <ul className="hou-list">{d.rules.map((r) => {
        const yes = on.includes(r.key);
        return (
          <li key={r.key} className={`agt-one${yes ? " is-on" : ""}${yes !== r.on ? " is-new" : ""}`}>
            <button type="button" role="switch" aria-checked={yes} aria-label={r.name} onClick={() => flip(r.key)}><i /><b>{yes ? "On" : "Off"}</b></button>
            <div><h3>{r.name}</h3><p>{r.does}</p></div>
            <Men ids={r.likes} all={d.players} Face={Face} word="like" />
            <Men ids={r.hates} all={d.players} Face={Face} word="hate" />
          </li>);
      })}</ul>
      {pick !== now ? (
        <section className="agt-one hou-save">
          <p><b>{up} player{up === 1 ? "" : "s"} happier, {down} unhappier.</b> {d.wait ? `You can change the rules again in ${d.wait} days.` : "After this, the rules stay for 30 days."}</p>
          <button type="button" className="gmo-btn" onClick={() => setPick(now)}>Undo</button>
          <button type="button" className="gmo-btn gmo-btn--go" disabled={!!d.wait} onClick={() => go({ do: "set", rules: on })}>Put them on the wall</button>
        </section>) : null}
      {d.log.length ? (
        <section className="agt-one">
          <h2>Who broke one</h2>
          <ul className="hou-log">{d.log.map((x, i) => (
            <li key={i} className={x.unfair ? "is-bad" : ""}><b>{x.name}</b><span>{x.rule}</span><strong>{{ sit: "Sat one game", fine: "Fined", drop: "Let off" }[x.act]}{x.coach ? " by the coach" : ""}</strong>{x.unfair ? <em>The room called it unfair</em> : null}</li>))}</ul>
        </section>) : null}
    </div>
  );
}
