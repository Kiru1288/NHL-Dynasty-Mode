import React, { useCallback, useEffect, useState } from "react";
import { createPortal } from "react-dom";
import { getSeriesRoom, setSeriesPlan } from "../../services/franchiseService";

/* Your plan for the next playoff game (backend: services/series_room.py). */

function Card({ c, on, busy, onPick }) {
  const tag = c.vs > 0 ? "Beats what they will probably do" : c.vs < 0 ? "Loses to what they will probably do" : "";
  return (
    <li className={on ? "is-on" : ""}>
      <div className="srm-fit"><strong>{c.worth}</strong><span>of 100</span></div>
      <div className="srm-what">
        <h3>{c.name}</h3>
        <p>{c.does}</p>
        <p><b>{c.why}.</b></p>
        <div>
          {c.coach ? <em>Your coach would pick this</em> : null}
          {tag ? <em className={c.vs > 0 ? "is-good" : "is-bad"}>{tag}</em> : null}
          {c.used ? <em className="is-bad">{c.used === 1 ? "Used last game. They have seen it" : `Used ${c.used} games running. They are ready for it`}</em> : null}
        </div>
      </div>
      <button type="button" disabled={busy || on} onClick={() => onPick(c.key)}>{on ? "Your plan" : "Pick this"}</button>
    </li>
  );
}

export default function SeriesRoom({ gamesPlayed }) {
  const [d, setD] = useState(null);
  const [open, setOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");

  useEffect(() => {
    let live = true;
    getSeriesRoom().then((r) => { if (live) setD(r?.room || null); }).catch(() => { if (live) setD(null); });
    return () => { live = false; };
  }, [gamesPlayed]);

  useEffect(() => {
    if (!open) return undefined;
    const esc = (e) => { if (e.key === "Escape") { e.stopPropagation(); setOpen(false); } };
    window.addEventListener("keydown", esc, true);
    return () => window.removeEventListener("keydown", esc, true);
  }, [open]);

  const pick = useCallback(async (plan) => {
    setBusy(true);
    setErr("");
    try {
      const r = await setSeriesPlan(plan);
      setD(r?.room || null);
    } catch (e) {
      setErr(String(e?.response?.data?.message || e?.message || "That did not work."));
    } finally {
      setBusy(false);
    }
  }, []);

  if (!d) return null;
  const now = d.plans.find((c) => c.key === d.pick);
  const last = d.log[d.log.length - 1];
  return (
    <>
      <button type="button" className="srm-open" onClick={() => setOpen(true)}>
        <span>{d.own ? "Your plan" : "Your coach's plan"} for game {d.game}</span>
        <b>{now?.name}</b>
        <i>Change</i>
      </button>
      {open ? createPortal(
        <div className="chp srm" role="dialog" aria-modal="true" aria-label="Series room">
          <header><h1>Plan game {d.game} against {d.opponent}</h1><button type="button" onClick={() => setOpen(false)}>Done</button></header>
          <div className="srm-body">
            <aside>
              <section className="srm-them">
                <small>{d.opponent} will probably play</small>
                <h2>{d.likely.name}</h2>
                <p>Beaten by: <b>{d.likely.beaten_by}</b></p>
              </section>
              <section className="srm-past">
                <h2>So far</h2>
                {last ? (
                  <ol>
                    {[...d.log].reverse().map((g) => (
                      <li key={g.game} className={g.won ? "is-won" : "is-lost"}>
                        <strong>{g.won ? "W" : "L"} {g.score}</strong>
                        <span>You: <b>{g.me}</b><br />Them: <b>{g.op}</b><br />{g.beat > 0 ? "Your plan beat theirs. " : g.beat < 0 ? "Their plan beat yours. " : ""}{g.text}.</span>
                      </li>
                    ))}
                  </ol>
                ) : <p>No games yet. Their coach picks a plan too.</p>}
              </section>
              <p className="srm-rule">Do the same thing twice in a row and it works 40% less. They adjust.</p>
            </aside>
            <div className="srm-plans">
              {err ? <p className="fd-err">{err}</p> : null}
              <ul>{d.plans.map((c) => <Card key={c.key} c={c} on={c.key === d.pick} busy={busy} onPick={pick} />)}</ul>
            </div>
          </div>
        </div>, document.body) : null}
    </>
  );
}
