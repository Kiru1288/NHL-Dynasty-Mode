import React from "react";
import { api } from "../../services/api";
import { liveTtsUrl } from "../../services/franchiseService";
import { TeamLogo } from "../../components/kit";
import "./DraftNight.css";

/** Draft night around the draft: the booth, the crowd's phones, the floor, the green room and your calls. */

const readOn = () => { try { return window.localStorage.getItem("dn.voice") === "1"; } catch { return false; } };

/** Reads the newest booth line aloud with the game's own announcers, when they are running. */
export function useBoothVoice(booth, mineOnly) {
  const [on, setOn] = React.useState(readOn);
  const [off, setOff] = React.useState(false); // the announcers are not running
  const audio = React.useRef(null);
  const no = booth?.no;
  React.useEffect(() => {
    if (!on || !no || mineOnly) return undefined;
    let dead = false;
    (async () => {
      const { data } = await api.post("/api/franchise/draft-night", { what: "voice" }).catch(() => ({ data: {} }));
      const keys = (data.keys || []).filter(Boolean);
      if (!dead) setOff(!keys.length);
      for (const k of keys) {
        for (let i = 0; i < 24 && !dead; i += 1) { // the voice is made while we wait
          const ok = await new Promise((done) => {
            const a = new Audio(liveTtsUrl(k));
            audio.current = a;
            a.onended = () => done(true);
            a.onerror = () => done(false);
            a.play().catch(() => done(false));
          });
          if (ok) break;
          await new Promise((r) => window.setTimeout(r, 400));
        }
      }
    })();
    return () => { dead = true; audio.current?.pause(); };
  }, [on, no, mineOnly]);
  const toggle = () => { const v = !on; setOn(v); try { window.localStorage.setItem("dn.voice", v ? "1" : "0"); } catch { /* private window */ } };
  return { on, off, toggle };
}

export function Booth({ night, onOpen }) {
  const b = night?.booth;
  const last = (n) => String(n).split(" ").slice(1).join(" ");
  return (
    <section className={`dn-booth${b?.mine ? " is-mine" : ""}`} aria-label="Broadcast booth" aria-live="polite">
      <span className="dn-live">Live</span>
      {b ? <div key={b.no}>{b.lines.map((l) => <p key={l.who}><b>{l.who.split(" ")[0]}</b>{l.text}</p>)}</div>
        : <div><p><b>{(night?.host || "Dana").split(" ")[0]}</b>Good evening. The clubs are at their tables, and the first name is about to be called.</p></div>}
      {night?.room ? <button type="button" className={`dk-btn${night.call || night.card.open ? " is-main" : ""}`} onClick={onOpen}>{night.call ? `Call ${last(night.call.name)}` : night.card.open ? "Fill in your draft card" : "What fans say"}</button> : null}
    </section>
  );
}

function Card({ card, act, busy }) {
  const done = card.rows.filter((r) => r.mine).length;
  return (
    <section className="dn-box dn-card">
      <h3>Your draft card<small>{card.open ? `$${card.prize / 1000}K for your scouts next season per right answer. All four: $${card.all / 1000}K extra.` : `${card.hit} right so far`}</small></h3>
      {card.rows.map((q) => (
        <div key={q.key} className="dn-q">
          <p>{q.q}</p>
          {card.open ? (
            <div role="radiogroup" aria-label={q.q}>{q.opts.map((o) => <button key={o.key} type="button" role="radio" aria-checked={q.mine === o.key} className={q.mine === o.key ? "is-on" : ""} disabled={busy} onClick={() => act({ what: "card", q: q.key, key: o.key })}>{o.name}</button>)}</div>
          ) : (
            <p className={q.right === true ? "is-good" : q.right === false ? "is-bad" : ""}><b>{q.opts.find((o) => o.key === q.mine)?.name || "No answer"}</b>{q.right === true ? " Right" : q.right === false ? ` Wrong. It was: ${q.is.toLowerCase()}` : q.mine ? " Still open" : ""}</p>
          )}
        </div>
      ))}
      {card.open ? <p className="dn-soft">{done === card.rows.length ? "Card is in. You can change it until the first pick." : "Closes at the first pick."}</p> : null}
    </section>
  );
}

function Call({ night, act, busy }) {
  const c = night.call;
  if (!c) return null;
  return (
    <section className="dn-box dn-call">
      <h3>{c.name} is on the phone<small>You took him #{c.no}. What do you tell him?</small></h3>
      {night.calls.map((o) => <button key={o.key} type="button" disabled={busy} onClick={() => act({ what: "call", id: c.id, key: o.key })}><b>"{o.name}"</b><small>{o.text}</small></button>)}
    </section>
  );
}

const Mood = ({ night }) => (
  <section className="dn-mood">
    <h3>Your fans <b>{night.mood >= 70 ? "love it" : night.mood >= 56 ? "are happy" : night.mood > 44 ? "wait and see" : night.mood > 30 ? "are not happy" : "are furious"}</b></h3>
    <i aria-hidden="true"><s style={{ width: `${night.mood}%` }} className={night.mood >= 56 ? "is-good" : night.mood <= 44 ? "is-bad" : ""} /></i>
    {night.why[0] ? <p><b className={night.why[0].by >= 0 ? "is-good" : "is-bad"}>{night.why[0].by >= 0 ? "+" : ""}{Math.round(night.why[0].by)}</b> {night.why[0].text}</p> : <p>They judge every pick you make tonight.</p>}
  </section>
);

/** Everything that happens around the picks. */
export default function Night({ night, act, busy, onOpen, onGet, order, voice }) {
  const [n, setN] = React.useState(8);
  if (!night?.room) return null;
  const waiting = night.room.filter((x) => !x.no).sort((a, b) => b.late - a.late);
  const last = night.said[0];
  const slot = (no) => order.find((s) => Number(s.overall_pick) === no);
  const quiet = !night.feed.length;
  return (
    <div className="dn">
      <Mood night={night} />
      <Call night={night} act={act} busy={busy} />
      {!night.call && last ? <p className="dn-said">{last.text}</p> : null}
      {night.card.open ? <Card card={night.card} act={act} busy={busy} /> : null}
      {night.floor.length ? (
        <details className="dn-box dn-floor">
          <summary>Clubs that want your man ({night.floor.length})</summary>
          {night.floor.map((f) => (
            <div key={`${f.tid}${f.id}`}>
              <TeamLogo team={{ team_id: f.tid, name: f.club, abbr: "" }} className="dn-logo" />
              <p><button type="button" className="dr-link" onClick={() => onOpen(f.id)}>{f.name}</button>#{f.no}, the {f.club} {f.text}</p>
              {slot(f.no) ? <button type="button" className="dk-btn is-main" disabled={busy} onClick={() => onGet(slot(f.no))}>Get #{f.no}</button> : null}
            </div>
          ))}
          <p className="dn-soft">They pick before you. Rumours can be wrong.</p>
        </details>
      ) : null}
      {waiting.length && !quiet ? (
        <details className="dn-box dn-room">
          <summary>Green room ({waiting.length} still waiting)</summary>
          <ul>{waiting.map((x) => <li key={x.id} className={x.late >= 8 ? "is-late" : ""}><button type="button" className="dr-link" onClick={() => onOpen(x.id)}>{x.name}</button><span>{x.pos}, #{x.rank}</span><em>{x.text}</em></li>)}</ul>
        </details>
      ) : null}
      <section className="dn-feed" aria-label="Live reactions">
        <header><h3>What people write</h3><button type="button" className="dk-btn" aria-pressed={voice.on} onClick={voice.toggle}>{voice.on ? (voice.off ? "Voices not running" : "Announcers on") : "Hear the announcers"}</button></header>
        {quiet ? <p className="dn-soft">Everybody has a phone in his hand. It starts with the first pick.</p> : null}
        <ul>
          {night.feed.slice(0, n).map((p, i) => (
            <li key={`${p.no}-${p.handle}-${p.text}`} className={`${p.mine ? "is-mine" : ""}${i < 3 ? " is-new" : ""}`}>
              {p.tid ? <TeamLogo team={{ team_id: p.tid, name: p.is, abbr: "" }} className="dn-logo" /> : <i className={`is-${p.who}`} aria-hidden="true">{p.is[0]}</i>}
              <div><b>{p.handle}</b><small>{p.is}, on pick {p.no}</small><p>{p.text}</p></div>
              <em>♥ {p.likes >= 1000 ? `${(p.likes / 1000).toFixed(1)}K` : p.likes}</em>
            </li>
          ))}
        </ul>
        {night.feed.length > n ? <button type="button" className="dr-more" onClick={() => setN(n + 20)}>Show more</button> : null}
      </section>
      {!night.card.open && night.card.rows.some((r) => r.mine) ? <Card card={night.card} act={act} busy={busy} /> : null}
    </div>
  );
}

/** The morning after, on top of the recap. */
export function FrontPage({ night }) {
  const [all, setAll] = React.useState(false);
  const p = night?.end?.paper;
  if (!p) return null;
  const e = night.end;
  return (
    <section className="dn-paper" aria-label="The morning paper">
      <div>
        <small>The morning after</small>
        <h2>{p.head}</h2>
        <p>{p.text}</p>
        <p className="dn-paper__out">
          <b className={e.fans >= 0 ? "is-good" : "is-bad"}>Fan trust {e.fans > 0 ? "+" : ""}{e.fans}</b>
          {night.card.rows.some((r) => r.mine) ? <b className={e.won ? "is-good" : ""}>Draft card {night.card.hit} of {night.card.rows.length}{e.won ? `, $${e.won / 1000}K for your scouts next season` : ""}</b> : null}
        </p>
        {p.quotes.length ? <div className="dn-paper__say">{p.quotes.map((q) => <blockquote key={q.handle + q.text}>{q.text}<cite>{q.handle}, pick {q.no}</cite></blockquote>)}</div> : null}
      </div>
      {p.lines.length ? <div><h3>Who was right</h3><ul>{(all ? p.lines : p.lines.slice(0, 5)).map((l) => <li key={l.text} className={l.good === true ? "is-good" : l.good === false ? "is-bad" : ""}>{l.text}</li>)}</ul>{p.lines.length > 5 ? <button type="button" className="dn-paper__all" onClick={() => setAll(!all)}>{all ? "Show fewer" : `Show all ${p.lines.length}`}</button> : null}</div> : null}
    </section>
  );
}
