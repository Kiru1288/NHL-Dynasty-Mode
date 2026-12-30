import React, { useCallback, useEffect, useState } from "react";
import { createPortal } from "react-dom";
import { challengeRun, getChallengeRun } from "../../services/franchiseService";
import { useGameUI } from "../../game/GameUIContext";
import "./ChallengeRoom.css";

/* The challenge you are in: this season's jobs, the dare, what points buy, and how far you are (backend: services/challenges.py). */

const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;

function Road({ c }) {
  const cells = Array.from({ length: c.of }, (_, i) => c.log[i] || null);
  return (
    <ol className="chw-road" aria-label="Seasons">
      {cells.map((r, i) => {
        const now = !r && i === c.log.length && c.status === "on";
        return (
          <li key={r?.season || `s${i}`} className={r ? (r.cup ? "is-cup" : r.made ? "is-in" : "is-out") : now ? "is-now" : ""}>
            <b>{r ? r.label : `Season ${i + 1}`}</b>
            <span>{r ? r.text : now ? "You are here" : "To come"}</span>
            {r?.jobs !== undefined ? <small>{plural(r.jobs, "job")} done{r.dare ? `. Dare: ${r.dare}` : ""}</small> : null}
          </li>
        );
      })}
    </ol>
  );
}

export function ChallengeRoom({ c, setC, onClose }) {
  const [say, setSay] = useState(null);
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    const esc = (e) => { if (e.key === "Escape") { e.stopPropagation(); onClose(); } };
    window.addEventListener("keydown", esc, true);
    return () => window.removeEventListener("keydown", esc, true);
  }, [onClose]);
  const send = async (body) => {
    setBusy(true);
    try {
      const res = await challengeRun(body);
      setC(res.challenge);
      setSay({ text: res.message });
    } catch (e) {
      setSay({ bad: true, text: e?.response?.data?.message || "That did not work. Is the game server running?" });
    }
    setBusy(false);
  };
  const on = c.status === "on";
  return createPortal(
    <div className="dk chr chw" role="dialog" aria-modal="true" aria-label={`Challenge: ${c.title}`}>
      <header className="chr-top">
        <h1>{c.title}</h1>
        <button type="button" onClick={onClose}>Back</button>
      </header>
      <main>
        <section className={`chw-goal is-${c.status}`}>
          <div>
            <h2>{on ? c.goal : c.status === "won" ? `You won the ${c.medal} medal` : "This challenge is over"}</h2>
            <p>{on ? c.pitch : `${c.why || ""} The house rules are off.`.trim()}</p>
          </div>
          {on ? <dl>{c.medals.map((m) => <div key={m.medal} className={`is-${m.medal}`}><dt>{m.medal}</dt><dd>{m.text}</dd></div>)}</dl> : <strong>{c.score ? `${c.score.toLocaleString()} score` : null}</strong>}
        </section>
        {say ? <p role="status" className={`chw-say${say.bad ? " is-bad" : ""}`}>{say.text}</p> : null}
        <Road c={c} />
        {on ? (
          <div className="chw-grid">
            <section className="chw-box">
              <h3>Jobs this season</h3>
              {c.jobs.length ? c.jobs.map((j) => (
                <div key={j.text} className={`chw-job${j.done ? " is-done" : ""}`}>
                  <b>{j.text}</b>
                  <span>{j.done ? "Done" : `${j.have} of ${j.need}`}</span>
                  <i aria-hidden="true"><u style={{ width: `${Math.min(100, (100 * j.have) / Math.max(1, j.need))}%` }} /></i>
                  <small>{j.done ? "Paid" : "Pays"} {plural(j.pays, "point")}</small>
                </div>
              )) : <p>Three new jobs come when the next season starts.</p>}
            </section>
            <section className="chw-box">
              <h3>The dare</h3>
              {c.dare ? (
                <div className="chw-dare is-on"><b>{c.dare.title}</b><p>{c.dare.text}. Hold it until the season ends for {plural(c.dare.pays, "point")}.</p></div>
              ) : c.dares.length ? (
                <>
                  <p>Take one more rule for this season only. You can choose until your tenth game, and you can say no.</p>
                  {c.dares.map((d) => (
                    <div key={d.key} className="chw-dare">
                      <b>{d.title}</b><p>{d.text}.</p>
                      <button type="button" disabled={busy} onClick={() => send({ do: "dare", key: d.key })}>Take it for {plural(d.pays, "point")}</button>
                    </div>
                  ))}
                </>
              ) : <p>No dare this season. Three new ones come next season.</p>}
            </section>
            <section className="chw-box">
              <h3>Your points<em>{c.points}</em></h3>
              {c.prizes.map((p) => (
                <div key={p.key} className="chw-prize">
                  <b>{p.name}</b><p>{p.text}</p>
                  <button type="button" disabled={busy || Boolean(p.no)} onClick={() => send({ do: "buy", key: p.key })}>{p.no && !p.no.startsWith("You need") ? p.no : `Buy for ${p.cost}`}</button>
                </div>
              ))}
            </section>
            <section className="chw-box is-wide">
              <h3>House rules</h3>
              <div className="chw-law">
                <ul>{c.rules.map((r) => <li key={r}>{r}</li>)}</ul>
                {c.used.length || c.limit ? (
                  <dl>
                    {c.used.map((u) => <div key={u.text} className={u.have >= u.of ? "is-bad" : ""}><dt>{u.text}</dt><dd>{u.have} of {u.of}</dd></div>)}
                    {c.limit ? <div className={c.pay > c.limit ? "is-bad" : ""}><dt>Payroll</dt><dd>${c.pay.toFixed(1)}M of ${c.limit.toFixed(1)}M</dd></div> : null}
                  </dl>
                ) : null}
              </div>
              {c.pass ? <p className="is-good">You hold a free pass. Your next trade or new signing uses it.</p> : null}
              {c.notes.length ? <details><summary>What changed at the start</summary><ul>{c.notes.map((n) => <li key={n}>{n}</li>)}</ul></details> : null}
            </section>
          </div>
        ) : null}
      </main>
    </div>,
    document.body,
  );
}

/** The tag on the hub, and the button on other screens. Draws nothing when no challenge is running. */
export default function ChallengeRun({ className = "chw-tag", always = false }) {
  const { franchiseState } = useGameUI();
  const mine = franchiseState?.challenge;
  const [c, setC] = useState(null);
  const [open, setOpen] = useState(false);
  const [err, setErr] = useState("");
  const show = useCallback(() => {
    setErr("");
    getChallengeRun().then((d) => { setC(d.challenge); setOpen(Boolean(d.challenge)); }).catch(() => setErr("The challenge did not load. Try again."));
  }, []);
  useEffect(() => {
    if (className !== "chw-tag") return undefined;
    window.addEventListener("nhl-open-challenge", show);
    return () => window.removeEventListener("nhl-open-challenge", show);
  }, [className, show]);
  if (!mine) return null;
  const running = mine.status === "on";
  return (
    <>
      {running || always ? (
        <button type="button" className={className} onClick={show}>
          <b>{mine.title}</b>
          <span>{err || (running ? `Season ${Math.min(mine.season, mine.of)} of ${mine.of}` : mine.status === "won" ? `${mine.medal} medal` : "Over")}</span>
        </button>
      ) : null}
      {open && c ? <ChallengeRoom c={c} setC={setC} onClose={() => setOpen(false)} /> : null}
    </>
  );
}
