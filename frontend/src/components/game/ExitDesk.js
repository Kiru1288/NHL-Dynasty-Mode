import React, { useState } from "react";

/* GM Office, "Exit meetings": clean-out day, one man at a time, and what became of the promises (backend: services/exit_meetings.py). */

const last = (n) => String(n || "").split(" ").slice(-1)[0];
const TOPIC = { body: "His body", coach: "The coach", ice: "Ice time", deal: "His contract", kid: "His summer", room: "The room" };
const OWED = {
  body: () => "his body, at the start of the season",
  coach: () => "a new club before the season starts",
  ice: () => "more ice, judged after 20 games",
  deal: () => "a new contract before his runs out",
  kid: () => "his summer work, seen at camp",
};

export default function ExitDesk({ data, act, reload, Face }) {
  const d = data.exit;
  const [pid, setPid] = useState(null);
  const [busy, setBusy] = useState(false);
  const left = d.men.filter((m) => !m.answer);
  const now = d.men.find((m) => m.pid === pid) || (d.open && left[0]) || d.men[0];
  const say = async (what) => {
    if (busy) return;
    setBusy(true);
    setPid(now.pid); // stay with him to read what came of it
    const r = await act({ action: "exit", pid: now.pid, what });
    if (r?.ok) await reload();
    setBusy(false);
  };
  const next = left.find((m) => m.pid !== now?.pid);
  return (
    <div className="agt ext">
      {!d.men.length ? (
        <section className="agt-one"><h2>Nobody at the door yet</h2><p>On the day after your season ends, the men who matter sit down with you. They tell you the truth, and what you promise is checked next season.</p></section>
      ) : (
        <section className="agt-one ext-day">
          <header><h2>{d.open ? (left.length ? "They want to talk before they go home" : "Everybody has gone home") : `Clean-out day ${d.season}`}</h2>
            <p>{d.open && left.length ? "If the summer moves on first, your assistant talks to them and promises nothing." : "What you promised is checked next season."}</p></header>
          <ul className="ext-line">{d.men.map((m) => (
            <li key={m.pid}><button type="button" aria-pressed={m === now} onClick={() => setPid(m.pid)}><Face p={m} size="sm" /><span><b>{last(m.name)}</b><small>{m.answer ? "Done" : TOPIC[m.kind]}</small></span></button></li>))}</ul>
          {now ? (
            <div className="ext-man">
              <Face p={now} size="lg" />
              <div>
                <h3>{now.name}{now.pos ? <small>{now.pos}, {now.age}, overall {now.ovr}</small> : null}</h3>
                <blockquote>{now.line}</blockquote>
                <p>{now.fact}</p>
              </div>
              {now.answer ? (
                <div className="ext-said">
                  <p><b>{now.staff ? "Your assistant said" : "You said"}: {now.choices.find((c) => c.key === now.answer)?.label}.</b> {now.result}</p>
                  {d.open && next ? <button type="button" className="gmo-btn gmo-btn--go" onClick={() => setPid(next.pid)}>Next: {last(next.name)}</button> : null}
                </div>
              ) : (
                <ul className="ext-acts">{now.choices.map((c) => (
                  <li key={c.key}><button type="button" className="gmo-btn" disabled={busy || !d.open} onClick={() => say(c.key)}>{c.label}</button><p>{c.does}</p></li>))}</ul>)}
            </div>) : null}
        </section>)}
      {d.due.length ? (
        <section className="agt-one">
          <h2>What you still owe them</h2>
          <ul className="ext-owed">{d.due.map((x, i) => <li key={i}><b>{x.name}</b><span>{OWED[x.kind]()}</span></li>)}</ul>
        </section>) : null}
      {d.log.length ? (
        <section className="agt-one">
          <h2>What became of it</h2>
          <ul className="ext-owed">{d.log.map((x, i) => <li key={i} className={x.ok ? "is-good" : "is-bad"}><b>{x.season}</b><span>{x.text}</span></li>)}</ul>
        </section>) : null}
    </div>
  );
}
