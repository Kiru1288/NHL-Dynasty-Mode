import React, { useCallback, useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import PlayerHeadshot from "../PlayerHeadshot";
import { ensurePlayerHeadshotFields } from "../../utils/playerHeadshots";
import { expansionDraftAction, getExpansionDraft } from "../../services/franchiseService";

/* Expansion draft (backend: services/expansion_club.py): one player from every club, in any order. */

const money = (v) => `$${Number(v).toFixed(1)}M`;
const nth = (n) => `${n}${n % 100 > 10 && n % 100 < 14 ? "th" : ["th", "st", "nd", "rd"][n % 10] || "th"}`;
const Face = ({ r }) => (
  <span className="fd-face"><PlayerHeadshot player={ensurePlayerHeadshotFields({ player_id: r.id, name: r.name, position: r.pos, age: r.age, ...(r.face || {}) })} size="sm" flag={null} number={null} showFlag={false} /></span>
);

function Offer({ c, busy, send }) {
  const o = c.offer;
  if (!o) return null;
  const take = o.kind === "take";
  return (
    <div className={`xd-offer${c.deal ? " is-on" : ""}`}>
      <p>
        <b>{c.deal ? "Deal made" : "They offer you a deal"}</b>
        {take ? `Take ${o.name} and his contract` : `Leave ${o.name} alone`}, and you get their {nth(o.round)}-round pick{o.year ? ` in ${o.year}` : ""}.
      </p>
      <button type="button" disabled={busy} onClick={() => send({ do: c.deal ? "no_deal" : "deal", team_id: c.team_id })}>{c.deal ? "Call it off" : "Take the deal"}</button>
    </div>
  );
}

export default function ExpansionDraftRoom() {
  const [d, setD] = useState(null);
  const [at, setAt] = useState(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const board = useRef(null);

  useEffect(() => {
    getExpansionDraft().then(setD).catch((e) => setErr(String(e?.response?.data?.message || e?.message || "The draft did not load.")));
  }, []);

  const send = useCallback(async (body) => {
    if (busy) return;
    setBusy(true);
    setErr("");
    try {
      const r = await expansionDraftAction(body);
      if (!r?.open) { window.location.reload(); return; } // every screen now belongs to the new roster
      setD(r);
      if (body.do === "pick") {
        const i = r.clubs.findIndex((c) => c.team_id === body.team_id);
        const next = [...r.clubs.slice(i + 1), ...r.clubs.slice(0, i)].find((c) => !c.took);
        if (next) setAt(next.team_id);
      }
      if (board.current) board.current.scrollTop = 0;
    } catch (e) {
      setErr(String(e?.response?.data?.message || e?.message || "That did not work."));
    } finally {
      setBusy(false);
    }
  }, [busy]);

  let body = <div className="fd-load">{err || "Calling the other clubs..."}</div>;
  if (d?.open && d.status === "results") {
    body = (
      <>
        <header className="fd-head">
          <div><small>{d.club}</small><h1>Your team ranks {nth(d.rank)} of {d.teams}</h1></div>
          <p className="fd-money"><b>{money(d.pay)}</b>payroll. The rest is for free agents and trades</p>
          <button type="button" className="fd-go" disabled={busy} onClick={() => send({ do: "close" })}>{d.mode === "start" ? "Start the first season" : "Get to work"}</button>
        </header>
        <div className="xd-team">
          {d.deals.length ? <p className="xd-got">Extra draft picks: {d.deals.map((x) => `${nth(x.round)} round from ${x.from}`).join(", ")}</p> : null}
          <ul>
            {d.picks.map((r) => (
              <li key={r.id}><Face r={r} /><strong>{Math.round(r.ovr)}</strong><span><b>{r.name}</b>{r.pos}, {r.age}, from {r.from}</span></li>
            ))}
          </ul>
        </div>
      </>
    );
  } else if (d?.open) {
    const b = d.books;
    const c = d.clubs.find((x) => x.team_id === at) || d.clubs.find((x) => !x.took) || d.clubs[0];
    const mine = d.clubs.filter((x) => x.took).map((x) => ({ ...x.rows.find((r) => r.id === x.took), from: x })).sort((x, y) => y.ovr - x.ovr);
    body = (
      <>
        <header className="fd-head">
          <div><small>{d.club}, expansion draft</small><h1>{b.n} of {b.of} players</h1></div>
          <p className="fd-money"><b>{money(b.pay)}</b>of {money(d.cap)} cap. At least {money(d.floor)}</p>
          <div className="fd-row">
            <button type="button" disabled={busy || b.n === b.of} onClick={() => send({ do: "fill" })}>Staff fills the rest</button>
            <button type="button" className="fd-go" disabled={busy || !!d.problem} onClick={() => send({ do: "finish" })}>Finish the draft</button>
          </div>
        </header>
        {err ? <p className="fd-err">{err}</p> : null}
        <div className="xd-body">
          <nav className="xd-clubs" aria-label="Clubs">
            {d.clubs.map((x) => (
              <button type="button" key={x.team_id} aria-pressed={x === c} className={`${x === c ? "is-on " : ""}${x.took ? "is-done" : ""}`} onClick={() => setAt(x.team_id)}>
                <b>{x.abbr}</b><span>{x.took ? x.rows.find((r) => r.id === x.took)?.name : x.offer ? "Offers a deal" : "Open"}</span>
              </button>
            ))}
          </nav>
          <section className="fd-board xd-board">
            <div className="xd-top">
              <h2>{c.club}</h2>
              <p>Take one of these. They keep {c.safe.map((r) => r.name).slice(0, 4).join(", ")} and others.</p>
              <Offer c={c} busy={busy} send={send} />
            </div>
            <ul className="fd-list" ref={board}>
              {c.rows.map((r) => (
                <li key={r.id} className={`${r.ok ? "" : "is-out"}${c.took === r.id ? " is-mine" : ""}`}>
                  <Face r={r} />
                  <div className="fd-who"><b>{r.name}</b><span>{r.pos}, {r.age}{c.tip === r.id ? <em>Staff likes him</em> : null}</span></div>
                  <div className="fd-num"><strong>{Math.round(r.ovr)}</strong><span>now</span></div>
                  <div className="fd-num is-pot"><strong>{Math.round(r.pot)}</strong><span>potential</span></div>
                  <div className="fd-num is-hit"><strong>{r.hit ? money(r.hit) : "Free"}</strong><span>{r.years} year{r.years === 1 ? "" : "s"}</span></div>
                  {!r.ok ? <p>Part of the deal</p>
                    : <button type="button" disabled={busy} onClick={() => send(c.took === r.id ? { do: "undo", team_id: c.team_id } : { do: "pick", team_id: c.team_id, player_id: r.id })}>{c.took === r.id ? "Put back" : "Take him"}</button>}
                </li>
              ))}
            </ul>
          </section>
          <aside className="fd-side">
            <p className={`xd-todo${d.problem ? "" : " is-ok"}`}>{d.problem || "Your team is complete."}</p>
            <div className="fd-need">
              {[["F", "Forwards"], ["D", "Defence"], ["G", "Goalies"]].map(([k, l]) => <p key={k} className={b[k] >= b.need[k] ? "is-full" : ""}><b>{b[k]}</b> {l}, need {b.need[k]}</p>)}
            </div>
            <ol>
              {mine.map((r) => <li key={r.id}><b>{Math.round(r.ovr)}</b><span>{r.name}</span><em>{r.pos}, {r.from.abbr}</em></li>)}
              {!mine.length ? <li className="is-none">Nobody yet.</li> : null}
            </ol>
          </aside>
        </div>
      </>
    );
  }
  const node = <div className="fd xd" role="dialog" aria-modal="true" aria-label="Expansion draft">{body}</div>;
  return typeof document === "undefined" ? node : createPortal(node, document.body);
}
