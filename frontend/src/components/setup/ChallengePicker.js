import React, { useEffect, useState } from "react";
import { createPortal } from "react-dom";
import { getChallenges } from "../../services/franchiseService";

/* Setup sheet: pick a challenge start (backend: services/challenges.py). */

const HARD = ["", "Easy", "Fair", "Hard", "Very hard", "Brutal"];

export default function ChallengePicker({ value, onPick }) {
  const [open, setOpen] = useState(false);
  const [list, setList] = useState(null);
  const [err, setErr] = useState("");

  useEffect(() => {
    if (!open) return undefined;
    getChallenges().then(setList).catch(() => setErr("The challenges did not load. Is the game server running?"));
    const esc = (e) => { if (e.key === "Escape") setOpen(false); };
    window.addEventListener("keydown", esc);
    return () => window.removeEventListener("keydown", esc);
  }, [open]);

  const pick = (c) => { onPick(c); setOpen(false); };
  const room = open ? (
    <div className="chp" role="dialog" aria-modal="true" aria-label="Pick a challenge">
      <header>
        <h1>Pick a challenge</h1>
        <button type="button" onClick={() => pick(null)}>No challenge</button>
        <button type="button" onClick={() => setOpen(false)}>Back</button>
      </header>
      <div className="chp-grid">
        {err ? <p className="chp-goal">{err}</p> : null}
        {(list || []).map((c) => (
          <article key={c.id} className={value?.id === c.id ? "is-on" : ""}>
            <header><h2>{c.title}</h2><span>{HARD[c.stars]}</span></header>
            <p className="chp-pitch">{c.pitch}</p>
            <p className="chp-goal">{c.goal}</p>
            <ul>{c.rules.map((r) => <li key={r}>{r}</li>)}</ul>
            {c.best ? <p className="chp-best">Your best: {c.best.medal}, {c.best.club}, {c.best.seasons} season{c.best.seasons === 1 ? "" : "s"}</p> : null}
            <dl>{c.medals.map((m) => <div key={m.medal} className={`is-${m.medal}`}><dt>{m.medal}</dt><dd>{m.text}</dd></div>)}</dl>
            <button type="button" onClick={() => pick(c)}>Take it on</button>
          </article>
        ))}
      </div>
    </div>
  ) : null;

  return (
    <>
      <button type="button" className={`chp-open${value ? " is-on" : ""}`} onClick={() => setOpen(true)}>
        <strong>{value ? value.title : "Challenge"}</strong>
        <span>{value ? value.goal : "None. Tap to pick one"}</span>
      </button>
      {room ? createPortal(room, document.body) : null}
    </>
  );
}
