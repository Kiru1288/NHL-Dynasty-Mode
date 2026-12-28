import React, { useRef, useState } from "react";
import PlayerHeadshot from "../PlayerHeadshot";
import { ensurePlayerHeadshotFields } from "../../utils/playerHeadshots";

/* GM Office, "Medical room": rest, push, operate or play hurt, and what it did to him (backend: services/medical_room.py). */

const games = (n) => `${n} ${n === 1 ? "game" : "games"}`;
const SPOT = { head: [60, 20], shoulder: [35, 58], hand: [19, 126], ribs: [70, 82], back: [60, 100], hip: [49, 122], leg: [47, 154], knee: [46, 180], foot: [44, 226] };
const BUTTON = { rest: "Let him rest", push: "Push the rehab", operate: "Operate", hurt: "Play him tonight" };

function Face({ p }) {
  return <span className="fd-face"><PlayerHeadshot player={ensurePlayerHeadshotFields({ player_id: p.id, name: p.name, position: p.pos, age: p.age, ...(p.face || {}) })} size="md" flag={null} number={null} showFlag={false} /></span>;
}

function Body({ part }) {
  const at = SPOT[part];
  return (
    <svg className="med-body" viewBox="0 0 120 240" role="img" aria-label={part ? `Hurt: ${part}` : "Hurt"}>
      <g fill="none" stroke="#2b2a4a" strokeLinecap="round" strokeLinejoin="round">
        <path d="M36 58 L24 92 L19 124 M84 58 L96 92 L101 124" strokeWidth="15" />
        <path d="M49 122 L46 180 L44 226 M71 122 L74 180 L76 226" strokeWidth="20" />
      </g>
      <path d="M34 48 Q60 40 86 48 L78 126 Q60 134 42 126 Z" fill="#2b2a4a" />
      <ellipse cx="60" cy="21" rx="14" ry="17" fill="#2b2a4a" />
      {at ? <g><circle cx={at[0]} cy={at[1]} r="17" fill="#ff4b3e" opacity=".38" /><circle cx={at[0]} cy={at[1]} r="9" fill="#ff4b3e" stroke="#fff" strokeWidth="3" /></g> : null}
    </svg>
  );
}

export default function MedicalDesk({ data, act, reload }) {
  const d = data.medical;
  const [id, setId] = useState("");
  const one = useRef(null);
  const p = d.hurt.find((x) => x.id === id) || d.hurt[0];
  const send = async (body) => { const r = await act({ action: "medical", ...body }); if (r?.ok) reload(); };
  const pick = (x) => { setId(x); if (window.innerWidth <= 860) setTimeout(() => one.current?.scrollIntoView({ block: "start" }), 30); };
  return (
    <div className="agt med">
      {p ? (
        <div className="agt-main">
          <nav className="agt-list" aria-label="Hurt players">
            <h2>{d.hurt.length} hurt</h2>
            {d.hurt.map((x) => (
              <button type="button" key={x.id} aria-pressed={x.id === p.id} className={x.id === p.id ? "is-on" : ""} onClick={() => pick(x.id)}>
                <strong>{x.left}</strong>
                <span><b>{x.name}</b><em>{x.label}</em></span>
                <small>{x.left === 1 ? "game left" : "games left"}</small>
              </button>
            ))}
          </nav>
          <section className="agt-one" key={p.id} ref={one}>
            <header className="med-top">
              <Face p={p} />
              <div>
                <small>{p.pos}, {p.age}, overall {p.ovr}</small>
                <h2>{p.name}</h2>
                <p><b>{p.label}.</b> {p.cause ? `He ${p.cause}. ` : ""}Missed {p.of - p.left} of {games(p.of)}.</p>
                <p className={`med-wish${p.wish ? " is-yes" : ""}`}>{p.wish ? "He wants to play as soon as he can." : "He wants to take his time."}</p>
              </div>
              <Body part={p.part} />
            </header>
            <div>
              <h3>What should he do?</h3>
              <ul className="med-plans">
                {p.options.map((o) => {
                  const on = p.plan === o.key;
                  return (
                    <li key={o.key} className={`${on ? "is-on" : ""}${o.ok || on ? "" : " is-off"}`}>
                      <h4>{o.label}</h4>
                      <strong>{o.key === "hurt" ? "Tonight" : on ? p.left : o.games}<small>{o.key === "hurt" ? "back in the lineup" : (on ? p.left : o.games) === 1 ? "game out" : "games out"}</small></strong>
                      <p>{on && o.key !== "rest" ? "This is the plan now." : o.line}</p>
                      {on ? <em>Your plan</em> : p.locked || !o.ok ? null : <button type="button" className={`gmo-btn${o.key === "hurt" ? " gmo-btn--go" : ""}`} disabled={p.plan === "push" && o.key === "rest"} onClick={() => send({ do: o.key, player_id: p.id })}>{BUTTON[o.key]}</button>}
                    </li>
                  );
                })}
              </ul>
            </div>
          </section>
        </div>
      ) : <section className="agt-one med-none">
        <h2>Nobody is hurt</h2>
        <p>When a player gets hurt you pick one of these for him.</p>
        <ul>
          <li><b>Rest</b>He comes back when he is ready.</li>
          <li><b>Push the rehab</b>Back sooner. It can flare up and cost more games.</li>
          <li><b>Operate</b>Out longer. The injury is gone for good.</li>
          <li><b>Play hurt</b>No games missed. He plays worse and can make it worse.</li>
        </ul>
      </section>}
      {d.tough.length || d.weak.length || d.log.length || d.hidden.length ? (
        <section className="agt-one agt-cols">
          {d.tough.length ? <div><h3>Playing hurt</h3><ul className="med-men">{d.tough.map((x) => (
            <li key={x.id}><Face p={x} /><span><b>{x.name}</b>{x.label}. {x.drop} overall worse for {games(x.left)}. {x.risk} in 100 that it gets worse.</span><button type="button" className="gmo-btn" onClick={() => send({ do: "sit", player_id: x.id })}>Rest him now</button></li>))}</ul></div> : null}
          {d.weak.length ? <div><h3>Weak spots</h3><ul className="med-men">{d.weak.map((x) => <li key={x.id}><Face p={x} /><span><b>{x.name}</b>His {x.part || "injury"} is a weak spot until {x.until}. He gets hurt more easily.</span></li>)}</ul></div> : null}
          {d.log.length ? <div><h3>How your plans went</h3><ul className="med-log">{d.log.map((x, i) => <li key={`${x.iso}${i}`} className={x.good ? "is-good" : "is-bad"}><strong>{x.good ? "✓" : "✗"}</strong><span><b>{x.name}</b>{x.text}.</span></li>)}</ul></div> : null}
          {d.hidden.length ? <div><h3>Who hid an injury in the playoffs</h3><ul className="med-log">{d.hidden.map((x) => <li key={x.id}><strong>{x.ovr}</strong><span><b>{x.name}, {x.club}</b>{x.label}</span></li>)}</ul></div> : null}
        </section>
      ) : null}
    </div>
  );
}
