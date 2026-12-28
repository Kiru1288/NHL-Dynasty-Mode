import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import PlayerHeadshot from "../PlayerHeadshot";
import { ensurePlayerHeadshotFields } from "../../utils/playerHeadshots";
import { fantasyDraftAction, getFantasyDraft } from "../../services/franchiseService";

/* Fantasy draft (backend: services/fantasy_draft.py). Covers the game until all 32 clubs have a team. */

const POS = [["ALL", "Everyone"], ["C", "Centres"], ["W", "Wingers"], ["D", "Defence"], ["G", "Goalies"]];
const SORT = { ovr: ["Best now", (a, b) => b.ovr - a.ovr], pot: ["Potential", (a, b) => b.pot - a.pot || b.ovr - a.ovr], hit: ["Cheapest", (a, b) => a.hit - b.hit || b.ovr - a.ovr], age: ["Youngest", (a, b) => a.age - b.age || b.ovr - a.ovr] };
const seat = (p) => (p === "C" || p === "G" ? p : ["D", "LD", "RD"].includes(p) ? "D" : "W");
const money = (v) => `$${Number(v).toFixed(1)}M`;
const nth = (n) => `${n}${n % 100 > 10 && n % 100 < 14 ? "th" : ["th", "st", "nd", "rd"][n % 10] || "th"}`;
const Face = ({ r }) => (
  <span className="fd-face"><PlayerHeadshot player={ensurePlayerHeadshotFields({ player_id: r.id, name: r.name, position: r.pos, age: r.age, ...(r.face || {}) })} size="sm" flag={null} number={null} showFlag={false} /></span>
);

export default function FantasyDraftRoom() {
  const [d, setD] = useState(null);
  const [busy, setBusy] = useState("");
  const [err, setErr] = useState("");
  const [pos, setPos] = useState("ALL");
  const [sort, setSort] = useState("ovr");
  const [q, setQ] = useState("");
  const [side, setSide] = useState("me");
  const [ask, setAsk] = useState(false);
  const list = useRef(null);

  useEffect(() => {
    getFantasyDraft().then(setD).catch((e) => setErr(String(e?.response?.data?.message || e?.message || "The draft did not load.")));
  }, []);

  const send = useCallback(async (body, tag = "x") => {
    if (busy) return;
    setBusy(tag);
    setErr("");
    try {
      const r = await fantasyDraftAction(body);
      if (!r?.open) { window.location.reload(); return; } // every screen now belongs to the new rosters
      setD(r);
      setAsk(false);
      if (list.current) list.current.scrollTop = 0;
    } catch (e) {
      setErr(String(e?.response?.data?.message || e?.message || "That did not work."));
    } finally {
      setBusy("");
    }
  }, [busy]);

  const rows = useMemo(() => {
    const s = q.trim().toLowerCase();
    const out = (d?.board || []).filter((r) => (pos === "ALL" || seat(r.pos) === pos) && (!s || r.name.toLowerCase().includes(s)));
    out.sort(SORT[sort][1]);
    return out.slice(0, 120);
  }, [d, pos, sort, q]);

  let body = <div className="fd-load">{err || "Setting up the draft..."}</div>;
  if (d?.open && d.status === "results") {
    const me = d.table.find((t) => t.mine);
    body = (
      <>
        <header className="fd-head">
          <div><small>Draft over</small><h1>You rank {nth(me.rank)} of {d.clubs}</h1></div>
          <button type="button" className="fd-go" disabled={!!busy} onClick={() => send({ do: "close" })}>Start the season</button>
        </header>
        <div className="fd-table">
          {d.table.map((t) => (
            <article key={t.team_id} className={t.mine ? "is-me" : ""}>
              <strong>{t.rank}</strong>
              <div><h3>{t.club}</h3><p>{t.plan}. {money(t.pay)} payroll</p></div>
              <ul>{t.best.map((p) => <li key={p.id}><Face r={p} /><span><b>{p.name}</b>{p.pos}, {Math.round(p.ovr)}</span></li>)}</ul>
            </article>
          ))}
        </div>
      </>
    );
  } else if (d?.open && !d.started) {
    body = (
      <div className="fd-intro">
        <small>Fantasy draft</small>
        <h1>Every team starts empty</h1>
        <p className="fd-slot">You pick <b>{nth(d.slot)}</b> of {d.clubs}</p>
        <ul>
          <li><b>{d.rounds} rounds.</b> The order flips every round, so late in one means early in the next.</li>
          <li><b>Contracts come along.</b> You have {money(d.me.cap)} for the whole team. Cheap young stars are gold.</li>
          <li><b>You need</b> 12 forwards, 6 defencemen and 2 goalies. Your farm team fills itself.</li>
        </ul>
        <div className="fd-row">
          <button type="button" className="fd-go" disabled={!!busy} onClick={() => send({ do: "start" })}>{busy ? "Drafting..." : "Start the draft"}</button>
          <button type="button" disabled={!!busy} onClick={() => send({ do: "auto_all" })}>Let my staff draft</button>
        </div>
        {err ? <p className="fd-err">{err}</p> : null}
      </div>
    );
  } else if (d?.open) {
    const m = d.me;
    const need = [["F", "Forwards", 12], ["C", "of them centres", 4], ["D", "Defence", 6], ["G", "Goalies", 2]];
    body = (
      <>
        <header className="fd-head">
          <div><small>Round {d.round} of {d.rounds}, pick {d.pick}</small><h1>Your pick</h1></div>
          <p className="fd-money"><b>{money(d.room)}</b>most you can spend on this pick</p>
          <div className="fd-row">
            <button type="button" className="fd-go" disabled={!!busy} onClick={() => send({ do: "auto" }, "auto")}>{busy === "auto" ? "Picking..." : "Staff picks for me"}</button>
            {ask
              ? <button type="button" disabled={!!busy} onClick={() => send({ do: "auto_all" }, "all")}>{busy === "all" ? "Drafting..." : "Yes, finish it all"}</button>
              : <button type="button" disabled={!!busy} onClick={() => setAsk(true)}>Staff finishes the draft</button>}
          </div>
        </header>
        {err ? <p className="fd-err">{err}</p> : null}
        <div className="fd-body">
          <section className="fd-board">
            <div className="fd-tools">
              {POS.map(([k, l]) => <button key={k} type="button" className={pos === k ? "is-on" : ""} onClick={() => setPos(k)}>{l}</button>)}
              <select value={sort} onChange={(e) => setSort(e.target.value)} aria-label="Sort by">{Object.entries(SORT).map(([k, v]) => <option key={k} value={k}>{v[0]}</option>)}</select>
              <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Find a player" aria-label="Find a player" />
            </div>
            <ul className="fd-list" ref={list}>
              {rows.map((r) => (
                <li key={r.id} className={r.no ? "is-out" : ""}>
                  <Face r={r} />
                  <div className="fd-who"><b>{r.name}</b><span>{r.pos}, {r.age}. Was {r.was}{d.tips.includes(r.id) ? <em>Staff likes him</em> : null}</span></div>
                  <div className="fd-num"><strong>{Math.round(r.ovr)}</strong><span>now</span></div>
                  <div className="fd-num is-pot"><strong>{Math.round(r.pot)}</strong><span>potential</span></div>
                  <div className="fd-num is-hit"><strong>{r.hit ? money(r.hit) : "Free"}</strong><span>{r.years} year{r.years === 1 ? "" : "s"}</span></div>
                  {r.no ? <p>{r.no}</p> : <button type="button" disabled={!!busy} onClick={() => send({ do: "pick", player_id: r.id }, r.id)}>{busy === r.id ? "..." : "Draft"}</button>}
                </li>
              ))}
              {!rows.length ? <li className="is-none">Nobody matches.</li> : null}
            </ul>
          </section>
          <aside className="fd-side">
            <div className="fd-need">
              {need.map(([k, l, n]) => <p key={k} className={m[k] >= n ? "is-full" : ""}><b>{m[k]}</b>/{n} {l}</p>)}
            </div>
            <div className="fd-cap"><i style={{ width: `${Math.min(100, (m.pay / m.cap) * 100)}%` }} /><span>{money(m.pay)} of {money(m.cap)}, {m.left} picks left</span></div>
            <div className="fd-tabs">
              <button type="button" className={side === "me" ? "is-on" : ""} onClick={() => setSide("me")}>My team</button>
              <button type="button" className={side === "log" ? "is-on" : ""} onClick={() => setSide("log")}>Since my last pick</button>
            </div>
            <ol>
              {side === "me"
                ? [...m.picks].sort((a, b) => b.ovr - a.ovr).map((r) => <li key={r.id}><b>{Math.round(r.ovr)}</b><span>{r.name}</span><em>{r.pos}, {r.hit ? money(r.hit) : "free"}</em></li>)
                : [...d.since].reverse().map((r) => <li key={r.id} className={r.mine ? "is-me" : ""}><b>{r.pick}</b><span>{r.name}</span><em>{r.pos}, {r.abbr}</em></li>)}
              {side === "me" && !m.picks.length ? <li className="is-none">Nobody yet.</li> : null}
            </ol>
          </aside>
        </div>
      </>
    );
  }
  const node = <div className="fd" role="dialog" aria-modal="true" aria-label="Fantasy draft">{body}</div>;
  return typeof document === "undefined" ? node : createPortal(node, document.body);
}
