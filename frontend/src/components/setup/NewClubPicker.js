import React, { useEffect, useState } from "react";
import { createPortal } from "react-dom";
import { CrestSVG } from "../legacy/crest";
import { getNewClubOptions } from "../../services/franchiseService";

/* Setup sheet: start as the 33rd club (backend: services/expansion_club.py). */

export function newClubCrest(colors, symbol) {
  return {
    shape: "circle",
    layers: [
      { id: "base", kind: "shape", shape: "circle", fill: colors.primary, stroke: colors.secondary, stroke_width: 8, x: 0, y: 0, scale: 1, rotation: 0, visible: true },
      { id: "mark", kind: "symbol", symbol, fill: colors.secondary, stroke: colors.neutral, stroke_width: 2, x: 0, y: 0, scale: 1, rotation: 0, visible: true },
    ],
  };
}

export default function NewClubPicker({ value, onPick, onClose }) {
  const [o, setO] = useState(null);
  const [err, setErr] = useState("");
  const [city, setCity] = useState(value?.abbr || "");
  const [nick, setNick] = useState(value?.nickname || "");
  const [look, setLook] = useState(value?.look || "gold");

  useEffect(() => {
    getNewClubOptions().then((r) => {
      setO(r);
      setCity((c) => c || r.cities[0].abbr);
      setNick((n) => n || r.nicknames[0].name);
    }).catch(() => setErr("The cities did not load. Is the game server running?"));
    const esc = (e) => { if (e.key === "Escape") onClose(); };
    window.addEventListener("keydown", esc);
    return () => window.removeEventListener("keydown", esc);
  }, [onClose]);

  let body = <p className="chp-goal">{err || "One moment..."}</p>;
  if (o) {
    const m = o.cities.find((c) => c.abbr === city) || o.cities[0];
    const l = o.looks.find((x) => x.id === look) || o.looks[0];
    const crest = newClubCrest(l.colors, o.nicknames.find((n) => n.name === nick)?.symbol || "star");
    const name = nick.trim();
    body = (
      <div className="ncp">
        <section className="ncp-now" style={{ background: l.colors.primary }}>
          <CrestSVG crest={crest} size={190} title={`${m.city} ${name}`} />
          <h2>{m.city} {name}</h2>
          <p>{m.size}, {m.conference} Conference</p>
          <button type="button" disabled={name.length < 2} onClick={() => onPick({ abbr: m.abbr, city: m.city, conference: m.conference, nickname: name, look: l.id, crest })}>Start this club</button>
          <p>You get one player from each of the 32 other clubs. You choose every one.</p>
        </section>
        <div className="ncp-form">
          <h3>City</h3>
          <div>{o.cities.map((c) => <button type="button" key={c.abbr} aria-pressed={c === m} className={c === m ? "is-on" : ""} onClick={() => setCity(c.abbr)}>{c.city}<small>{c.size}</small></button>)}</div>
          <h3>Name</h3>
          <div>{o.nicknames.map((n) => <button type="button" key={n.name} aria-pressed={n.name === nick} className={n.name === nick ? "is-on" : ""} onClick={() => setNick(n.name)}>{n.name}</button>)}</div>
          <label>Or write your own <input value={nick} maxLength={20} onChange={(e) => setNick(e.target.value.replace(/[^\p{L}\p{N} .'&-]/gu, ""))} /></label>
          <h3>Colours</h3>
          <div>{o.looks.map((x) => <button type="button" key={x.id} aria-pressed={x === l} className={x === l ? "is-on" : ""} onClick={() => setLook(x.id)}><i style={{ background: `linear-gradient(90deg, ${x.colors.primary} 60%, ${x.colors.secondary} 60%)` }} />{x.name}</button>)}</div>
          <p>You can redraw the crest, jerseys and arena in the Design Studio.</p>
        </div>
      </div>
    );
  }
  return createPortal(
    <div className="chp" role="dialog" aria-modal="true" aria-label="Build a new club">
      <header><h1>Build a new club</h1><button type="button" onClick={onClose}>Back</button></header>
      {body}
    </div>, document.body);
}
