import React, { useEffect, useMemo, useState } from "react";
import ReplayRoom from "../live/ReplayRoom";
import "../../styles/live-game.css";

/* GM Office, "Goal tapes": every goal of yours you watched live, to replay from any side (backend: services/goal_tapes.py). */

const PER = { 1: "1st period", 2: "2nd period", 3: "3rd period", 4: "Overtime" };
const day = (iso) => { const d = new Date(`${iso}T12:00:00`); return Number.isNaN(d.getTime()) ? "" : d.toLocaleDateString("en-CA", { day: "numeric", month: "short", year: "numeric" }); };
const when = (r) => `${PER[r.period] || "Overtime"}${r.clock ? `, ${r.clock}` : ""}`;

export default function TapesDesk({ data, act, reload }) {
  const d = data.tapes;
  const [id, setId] = useState(d.rows[0]?.id || 0);
  const [tape, setTape] = useState(null);
  const [who, setWho] = useState("");
  const [only, setOnly] = useState(false);
  const row = d.rows.find((r) => r.id === id);

  useEffect(() => {
    if (!id) return undefined;
    let on = true;
    setTape(null);
    act({ action: "tapes", do: "load", id }, { silent: true }).then((r) => { if (on && r?.clip) setTape(r); });
    return () => { on = false; };
  }, [id, act]);

  const roster = useMemo(() => new Map(Object.entries(tape?.roster || {})), [tape]);
  const names = useMemo(() => {
    const n = {};
    d.rows.forEach((r) => { n[r.scorer] = (n[r.scorer] || 0) + 1; });
    return Object.entries(n).sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
  }, [d.rows]);
  const rows = d.rows.filter((r) => (!who || r.scorer === who) && (!only || r.star));
  const send = async (body) => { const r = await act({ action: "tapes", ...body }); if (r?.ok) reload(); };

  if (!d.rows.length) return <div className="agt"><section className="agt-ask"><h2>No tapes yet</h2><p>Watch a game live. Every goal your team scores is kept here, and you can replay it from any side.</p></section></div>;
  return (
    <div className="agt tap">
      {row ? (
        <section className="agt-one tap-show">
          <header>
            <div><h2>{row.scorer}</h2><p>{when(row)}. {row.assists.length ? `From ${row.assists.join(" and ")}.` : "No assist."} {day(row.iso)}</p></div>
            <h2>{row.away} {row.away_score} – {row.home_score} {row.home}</h2>
          </header>
          {tape?.id === id ? <ReplayRoom key={id} clip={tape.clip} why="goal" colors={tape.colors} teams={tape.teams} roster={roster} tag="Drag to turn the camera" turn /> : <div className="tap-wait">Loading the tape…</div>}
        </section>
      ) : null}
      <section className="agt-one">
        <div className="tap-bar">
          <h2>Your goals</h2>
          <div className="opl-row">
            <select aria-label="Who scored" value={who} onChange={(e) => setWho(e.target.value)}><option value="">Everybody</option>{names.map(([n, k]) => <option key={n} value={n}>{n} ({k})</option>)}</select>
            <button type="button" className={`gmo-btn${only ? " gmo-btn--go" : ""}`} aria-pressed={only} onClick={() => setOnly(!only)}>Only starred</button>
          </div>
        </div>
        <p>The last {d.roll} goals you watched stay here. Star a goal to keep it for good.</p>
        <ul className="tap-list">{rows.map((r) => (
          <li key={r.id} className={r.id === id ? "is-on" : ""}>
            <button type="button" className="tap-go" onClick={() => { setId(r.id); window.scrollTo({ top: 0 }); }}><b>{r.scorer}</b><span>{when(r)}, {day(r.iso)}{r.playoffs ? ", playoffs" : ""}</span><strong>{r.away} {r.away_score} – {r.home_score} {r.home}</strong></button>
            <button type="button" className={`tap-ico${r.star ? " is-star" : ""}`} aria-pressed={r.star} aria-label={r.star ? `Stop keeping this goal by ${r.scorer}` : `Keep this goal by ${r.scorer} for good`} onClick={() => send({ do: "star", id: r.id })}>{r.star ? "★" : "☆"}</button>
            <button type="button" className="tap-ico" aria-label={`Throw away this goal by ${r.scorer}`} onClick={() => { if (r.id === id) setId(d.rows.find((x) => x.id !== r.id)?.id || 0); send({ do: "drop", id: r.id }); }}>×</button>
          </li>))}
        </ul>
        {!rows.length ? <p>None. Star a goal to see it here.</p> : null}
      </section>
    </div>
  );
}
