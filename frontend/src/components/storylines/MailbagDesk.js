import React, { useEffect, useState } from "react";
import { arr, s, num, Face } from "./benchBuzzShared";
import { answerBenchBuzzMailbag } from "../../services/franchiseService";
import "./FanMail.css";

const STATUS = { open: "Open", kept: "Kept", broken: "Broken" };
const daysLeft = (n) => (num(n) == null ? "Judged when the season ends" : `${n} day${Number(n) === 1 ? "" : "s"} left`);

/** The weekly fan mail: pick a letter, read it, answer it. Some answers are promises, and the fans keep track. */
export default function MailbagDesk({ features, onRefresh }) {
  const [local, setLocal] = useState(null);
  const [openId, setOpenId] = useState("");
  const [busy, setBusy] = useState("");
  const [err, setErr] = useState("");
  const incoming = features?.mailbag;
  useEffect(() => { setLocal(null); }, [incoming?.week_key, incoming?.answered_count]);
  const data = local || incoming;
  if (!data || data.error) {
    return (
      <section className="fm dk"><header className="fm-head"><h2>Fan mail</h2></header>
        <p className="dk-none">{data ? "The mail was not sorted this week. Play a day and it will be." : "Fan mail needs the newest game server. Restart the backend and open this page again."}</p>
      </section>
    );
  }
  const letters = arr(data.letters);
  const promises = arr(data.promises);
  const history = arr(data.history);
  const letter = letters.find((l) => l.id === openId) || letters.find((l) => !l.answered) || letters[0];
  const waiting = letters.filter((l) => !l.answered).length;
  const fans = num(data.fan_confidence);
  const before = num(data.fan_confidence_last_week);
  const move = fans != null && before != null ? Math.round(fans - before) : 0;

  const send = async (replyId) => {
    setBusy(replyId);
    setErr("");
    try {
      const res = await answerBenchBuzzMailbag(letter.id, replyId);
      setOpenId(letter.id);
      if (res?.bench_buzz_features?.mailbag) setLocal(res.bench_buzz_features.mailbag);
      onRefresh?.();
    } catch (e) {
      const why = e?.response?.data?.detail;
      setErr(typeof why === "string" ? why : "The reply was not sent. Try again.");
    } finally {
      setBusy("");
    }
  };

  return (
    <section className="fm dk">
      <header className="fm-head">
        <div>
          <h2>Fan mail</h2>
          <p>{s(data.week_label)}. {waiting ? `${waiting} letter${waiting === 1 ? "" : "s"} waiting for you.` : letters.length ? "All answered." : "No letters this week."}</p>
        </div>
        <dl>
          <div><dt>Fans</dt><dd>{fans == null ? "–" : Math.round(fans)}{move ? <small className={move > 0 ? "is-up" : "is-down"}>{move > 0 ? `+${move}` : move} this week</small> : null}</dd></div>
          <div><dt>Trust in you</dt><dd>{num(data.fan_trust_in_gm) == null ? "–" : Math.round(data.fan_trust_in_gm)}</dd></div>
        </dl>
      </header>
      <div className="fm-body">
        <nav className="fm-list" aria-label="Letters">
          {letters.map((l) => (
            <button key={l.id} type="button" className={`${l.id === letter?.id ? "is-on" : ""} ${l.answered ? "is-done" : ""}`} aria-pressed={l.id === letter?.id} onClick={() => { setOpenId(l.id); setErr(""); }}>
              <b>{s(l.subject)}</b>
              <span>{s(l.author)}, {s(l.town)}</span>
              {l.answered ? <em>Answered</em> : null}
            </button>
          ))}
          {!letters.length ? <p className="dk-none">New letters come every week.</p> : null}
        </nav>
        {letter ? (
          <article className="fm-letter">
            <div className="fm-paper">
              {letter.player_id ? <Face row={{ ...letter, name: letter.player_name }} px={96} /> : null}
              <h3>{s(letter.subject)}</h3>
              <p>{s(letter.body)}</p>
              <p className="fm-sign">{s(letter.author)}, {s(letter.town)}</p>
            </div>
            {arr(letter.facts).filter(Boolean).length ? <ul className="fm-facts">{arr(letter.facts).filter(Boolean).map((f) => <li key={f}>{f}</li>)}</ul> : null}
            {err ? <p className="fm-err" role="alert">{err}</p> : null}
            {letter.answered ? (
              <div className="fm-sent">
                <h4>You wrote back</h4>
                <p>{s(letter.answered.text)}</p>
                <b>{s(letter.answered.effect_preview)}</b>
              </div>
            ) : (
              <div className="fm-replies">
                <h4>Write back</h4>
                {arr(letter.replies).map((r) => (
                  <button key={r.id} type="button" className={r.promise ? "is-promise" : ""} disabled={Boolean(busy)} onClick={() => send(r.id)}>
                    <b>{busy === r.id ? "Sending" : s(r.label)}{r.promise ? <i>Promise</i> : null}</b>
                    <span>{s(r.text)}</span>
                    {r.promise ? <span className="fm-term">{s(r.promise.text)}{r.promise.days ? `, ${r.promise.days} days` : ""}</span> : null}
                    <small>{s(r.effect_preview)}</small>
                  </button>
                ))}
              </div>
            )}
          </article>
        ) : <div />}
        <aside className="fm-side">
          <section>
            <h3>Your promises</h3>
            {promises.map((p) => (
              <div key={p.id} className={`fm-promise is-${s(p.status)}`}>
                <b>{s(p.text)}</b>
                <span>{p.status === "open" ? [daysLeft(p.left), p.progress].filter(Boolean).join(". ") : `Made to ${s(p.author)}`}</span>
                <em>{STATUS[p.status] || s(p.status)}</em>
              </div>
            ))}
            {!promises.length ? <p>You have not promised the fans anything. A kept promise wins them over. A broken one costs more.</p> : null}
          </section>
          {history.length ? (
            <section>
              <h3>Past replies</h3>
              {history.slice(0, 5).map((h) => <div key={h.letter_id} className="fm-past"><b>{s(h.subject)}</b><span>{s(h.author)}: {s(h.label)}</span></div>)}
            </section>
          ) : null}
        </aside>
      </div>
    </section>
  );
}
