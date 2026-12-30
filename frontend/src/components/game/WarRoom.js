import React, { useCallback, useEffect, useState } from "react";
import { api } from "../../services/api";
import { RateChip, TeamLogo } from "../kit";
import PlayerFace from "../PlayerFace";
import { flagApiUrl, resolveCountryCode } from "../../utils/countryFlags";
import "./WarRoom.css";

/** What to do before the draft: your plan for each pick, and everybody who argues about it. */

const money = (n) => (Math.abs(n) >= 1e6 ? `$${(n / 1e6).toFixed(2)}M` : `$${Math.round(n / 1000)}K`);
const span = (r) => (r && r[1] ? (r[0] === r[1] ? r[1] : `${r[0]}–${r[1]}`) : "?");

function Who({ p, onOpen, big }) {
  const code = resolveCountryCode(p.country);
  return (
    <span className={`wr-who has-face${big ? " is-big" : ""}`}>
      <PlayerFace p={p} size={big ? 64 : 44} />
      <button type="button" onClick={() => onOpen(p.id)}>{p.name}</button>
      <small><b>{p.pos}</b>{p.rank ? `, #${p.rank} on the list` : ""}{p.club ? `, ${p.club}` : ""}{code ? <img src={flagApiUrl(code, 40)} alt={p.country} /> : null}</small>
    </span>
  );
}

function Plan({ d, send, busy, onOpen }) {
  return (
    <section className="wr-box wr-plan" id="wr-plan">
      <header><h2>Your plan</h2><p>Pick one way to draft. The names below follow it.</p></header>
      <div className="wr-ways" role="radiogroup" aria-label="How you draft">
        {d.plans.map((p) => (
          <button key={p.key} type="button" role="radio" aria-checked={p.on} className={p.on ? "is-on" : ""} disabled={busy} onClick={() => send({ what: "plan", key: p.key })}><b>{p.name}</b><small>{p.text}</small></button>
        ))}
      </div>
      {d.plan.map((pk) => (
        <article key={`${pk.overall}-${pk.round}`} className="wr-pick">
          <h3><b>{pk.guess ? "About " : ""}#{pk.overall}</b><small>Round {pk.round}{pk.via ? `, from ${pk.via}` : ""}</small></h3>
          <ul>
            {pk.men.map((m) => (
              <li key={m.id} className={`is-${m.kind}`}>
                <span className="wr-odds"><b>{m.chance}%</b><small>{m.title}</small></span>
                <Who p={m} onOpen={onOpen} />
                <span className="wr-nums"><span><RateChip text={span(m.ovr)} /><small>OVR</small></span><span className="is-pot"><RateChip text={span(m.pot)} /><small>POT</small></span></span>
                <p>{m.why}{m.file < 30 ? " You barely know him." : ""}</p>
                <button type="button" className={`wr-btn${m.starred ? " is-on" : ""}`} disabled={busy} aria-pressed={m.starred} onClick={() => send({ what: "star", id: m.id })}>{m.starred ? "★ Listed" : "☆ Shortlist"}</button>
              </li>
            ))}
          </ul>
        </article>
      ))}
      {!d.plan.length ? <p className="wr-none">You have no picks in the first four rounds. Trade for one.</p> : null}
    </section>
  );
}

function Argument({ a, d, send, busy, onOpen }) {
  const back = a.did === "both" && !a.answer;
  return (
    <article className={`wr-card${a.did ? " is-done" : ""}`}>
      <h3>Your scouts disagree</h3>
      <Who p={a} onOpen={onOpen} big />
      <div className="wr-sides">
        <p className="is-yes"><b>{a.yes.name}</b><small>{a.yes.is}</small>Take him. {cap(a.for)}.</p>
        <p className="is-no"><b>{a.no.name}</b><small>{a.no.is}</small>Leave him. {cap(a.against)}.</p>
      </div>
      {a.end ? <p className="wr-end">{a.end}</p> : a.did ? (
        <p className="wr-end">{back ? "Both are watching him again." : a.answer ? `They went back and agree now: ${a.answer === "good" ? "he is worth more than his ranking." : "he is not worth his ranking."}` : `You backed ${a[a.did].name}. The draft will show who was right.`}</p>
      ) : (
        <footer>
          <button type="button" className="wr-btn is-yes" disabled={busy} onClick={() => send({ what: "arg", id: a.id, key: "yes" })}>Back {first(a.yes.name)}</button>
          <button type="button" className="wr-btn is-no" disabled={busy} onClick={() => send({ what: "arg", id: a.id, key: "no" })}>Back {first(a.no.name)}</button>
          <button type="button" className="wr-btn" disabled={busy} onClick={() => send({ what: "arg", id: a.id, key: "both" })}>Send both back, {money(d.cost.both)}</button>
        </footer>
      )}
    </article>
  );
}

function Story({ x, d, send, busy, onOpen }) {
  const wait = ["look", "ask"].includes(x.did) && !x.answer;
  return (
    <article className={`wr-card${x.did && !(x.did === "ask" && x.answer) ? " is-done" : ""}`}>
      <h3>{x.out ? "Everybody is talking" : "Only you heard this"}</h3>
      <Who p={x} onOpen={onOpen} big />
      <p className="wr-say">{x.text}</p>
      {x.end ? <p className="wr-end">{x.end}</p> : x.answer ? <p className={`wr-end${x.sure ? " is-sure" : ""}`}>{x.sure ? "" : "He told you: "}{x[x.answer]}{x.sure ? "" : " Men do not always tell the truth about themselves."}</p>
        : wait ? <p className="wr-end">{x.did === "look" ? "Your people are asking around." : "You called him. He will call back."}</p>
          : x.did === "leave" ? <p className="wr-end">You left it alone.</p> : null}
      {!x.did || (x.did === "ask" && x.answer && !x.sure && !d.over) ? (
        <footer>
          <button type="button" className="wr-btn is-main" disabled={busy} onClick={() => send({ what: "story", id: x.id, key: "look" })}>Find out for sure, {money(d.cost.look)}</button>
          {!x.did ? <button type="button" className="wr-btn" disabled={busy} onClick={() => send({ what: "story", id: x.id, key: "ask" })}>Ask him yourself, free</button> : null}
          {!x.did ? <button type="button" className="wr-btn" disabled={busy} onClick={() => send({ what: "story", id: x.id, key: "leave" })}>Leave it</button> : null}
        </footer>
      ) : null}
    </article>
  );
}

function Tip({ t, d, send, busy, onOpen }) {
  return (
    <article className={`wr-card${t.did ? " is-done" : ""}`}>
      <h3>A tip from {t.from}</h3>
      <Who p={t} onOpen={onOpen} big />
      <p className="wr-say">{t.line}</p>
      <p className="wr-src">{cap(t.from.split(" ")[0])} {t.job}. {t.from_all ? `Right ${t.from_right} of ${t.from_all} times.` : "First tip you ever got from there."}</p>
      {t.end ? <p className="wr-end">{t.end}</p> : t.did ? (
        <p className={`wr-end${t.answer ? " is-sure" : ""}`}>{t.did === "leave" ? "You let it go." : t.answer === "good" ? "It was a good tip. He is on your shortlist now." : t.answer ? "Nothing there. A nice boy, not a pro." : "Your scout is on the road to see him."}</p>
      ) : (
        <footer>
          <button type="button" className="wr-btn is-main" disabled={busy} onClick={() => send({ what: "tip", id: t.id, key: "check" })}>Send a scout, {money(d.cost.tip)}</button>
          <button type="button" className="wr-btn" disabled={busy} onClick={() => send({ what: "tip", id: t.id, key: "leave" })}>Let it go</button>
        </footer>
      )}
    </article>
  );
}

const cap = (t) => String(t || "").replace(/^./, (c) => c.toUpperCase());
const first = (n) => String(n || "").split(" ")[0];

function Scouts({ d, onOpen }) {
  const guy = Object.fromEntries(d.guys.map((g) => [g.scout.id, g]));
  return (
    <section className="wr-box wr-scouts">
      <header><h2>Every scout's one man</h2><p>{d.guys.length ? "Draft him, and that scout works faster for you next season." : "In January each scout names the one man he would fight for."}</p></header>
      <ul>
        {d.record.map((r) => {
          const g = guy[r.id];
          return (
            <li key={r.id}>
              <span className="wr-sc"><b>{r.name}</b><small>{r.is}, {r.region === "Goaltending" ? "goalies" : r.region}</small></span>
              <span className="wr-rec"><b>{r.all ? `${r.right} of ${r.all}` : "New"}</b><small>{r.all ? "calls right" : "no calls yet"}</small></span>
              {g ? <div><Who p={g} onOpen={onOpen} /><p>{g.end || `"${cap(g.why)}."`}</p></div> : <div className="wr-none">{r.loyal ? "You drafted his man. He works faster this season." : "No name yet."}</div>}
            </li>
          );
        })}
      </ul>
    </section>
  );
}

function Mock({ d, onOpen }) {
  if (!d.mock) return null;
  return (
    <section className="wr-box wr-mock">
      <header><h2>Mock draft</h2><p>{d.writer} guesses round one. The guess changes during the season.</p></header>
      <ol>
        {d.mock.rows.map((r) => {
          const by = r.was ? r.was - r.no : 0;
          return (
            <li key={r.no} className={r.mine ? "is-mine" : ""}>
              <b>{r.no}</b><TeamLogo team={{ team_id: r.tid, name: r.tname, abbr: "" }} className="wr-logo" />
              <button type="button" onClick={() => onOpen(r.id)} title={r.name}>{r.name.replace(/^(\S)\S+ /, "$1. ")}</button><small>{r.pos}</small>
              <em className={by > 0 ? "is-up" : by < 0 ? "is-down" : ""}>{by > 0 ? `▲${by}` : by < 0 ? `▼${-by}` : r.was || !d.mock.rows.some((x) => x.was) ? "" : "New"}</em>
            </li>
          );
        })}
      </ol>
    </section>
  );
}

export default function WarRoom({ onOpenProspect, refreshKey, onChanged }) {
  const [d, setD] = useState(null);
  const [busy, setBusy] = useState(false);
  const [note, setNote] = useState("");
  useEffect(() => {
    let dead = false;
    api.get("/api/franchise/war-room").then((r) => !dead && setD(r.data)).catch((e) => !dead && setNote(e?.response?.status === 404 ? "The war room is new. Save your game, then restart the game server to open it." : e?.response?.data?.detail || "The war room could not be opened. Try again."));
    return () => { dead = true; };
  }, [refreshKey]);
  const send = useCallback(async (body) => {
    setBusy(true);
    setNote("");
    try {
      const { data } = await api.post("/api/franchise/war-room", body);
      setD(data.room);
      setNote(data.message || "");
      onChanged?.(body);
    } catch (e) {
      setNote(e?.response?.data?.detail || "That did not go through. Try again.");
    } finally {
      setBusy(false);
    }
  }, [onChanged]);

  if (!d) return <p className="wr-wait">{note || "Opening the war room"}</p>;
  const go = (n) => {
    if (n.do === "scout") send({ what: "scout", id: n.id });
    else document.getElementById(n.do === "plan" ? "wr-plan" : "wr-talk")?.scrollIntoView({ behavior: "smooth", block: "start" });
  };
  const props = { d, send, busy, onOpen: onOpenProspect };
  const open = (x) => (!x.did ? 0 : 1);
  const talk = [
    ...d.args.map((a) => [open(a), a.at, <Argument key={`a${a.id}`} a={a} {...props} />]),
    ...d.stories.map((x) => [open(x), x.at, <Story key={`s${x.id}`} x={x} {...props} />]),
    ...d.tips.map((t) => [open(t), t.at, <Tip key={`t${t.id}`} t={t} {...props} />]),
  ].sort((a, b) => a[0] - b[0] || b[1] - a[1]);
  return (
    <div className="wr">
      <section className="wr-next" aria-label="Do this next">
        <h2>{d.over ? "The draft is over" : d.next.length ? "Do this next" : "All set"}<small>{d.over ? "The next class comes with the new season." : `${money(d.left)} left for scouting`}</small></h2>
        <ol>
          {d.next.map((n, i) => (
            <li key={`${n.do}${n.id || i}`}><button type="button" disabled={busy} onClick={() => go(n)}><b>{i + 1}</b><span><strong>{n.head}</strong><small>{n.why}</small></span>{n.cost ? <em>{money(n.cost)}</em> : <em>Go</em>}</button></li>
          ))}
          {!d.next.length && !d.over ? <li className="wr-none">Nothing is waiting for you. Your scouts are at work.</li> : null}
        </ol>
      </section>
      {note ? <p className="wr-note" role="status">{note}</p> : null}
      <div className="wr-cols">
        <div>
          {d.over ? null : <Plan {...props} />}
          <Scouts {...props} />
        </div>
        <div>
          <section className="wr-box wr-talk" id="wr-talk">
            <header><h2>What people say</h2><p>{talk.some((x) => !x[0]) ? "Some of it is true." : talk.length ? "Nothing new." : "It is quiet. Arguments, stories and tips show up here."}</p></header>
            {talk.map((x) => x[2])}
          </section>
          <Mock {...props} />
          {d.last ? (
            <section className="wr-box wr-last"><header><h2>{d.last.year}: who was right</h2></header><ul>{d.last.lines.map((l) => <li key={l.text} className={l.good === true ? "is-good" : l.good === false ? "is-bad" : ""}>{l.text}</li>)}</ul></section>
          ) : null}
        </div>
      </div>
    </div>
  );
}
