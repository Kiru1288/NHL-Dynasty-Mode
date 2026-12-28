import React, { useCallback, useEffect, useRef, useState } from "react";

/* GM Office, "Your plays": draw a play for the attacking zone, see its odds at once (backend: services/own_plays.py). */

const ROLES = ["LW", "C", "RW", "LD", "RD"];
const X0 = 122;
const pct = (v) => `${Math.round(v * 100)}%`;
const copy = (s) => ({ who: s.who, pos: Object.fromEntries(ROLES.map((r) => [r, [...s.pos[r]]])) });
const EXAMPLES = [
  ["Back door", [["LD", { LD: [139, 32] }], ["LW", { LW: [172, 16], C: [187, 40], RW: [166, 72], LD: [141, 22] }], ["RW", { LW: [174, 17], C: [181, 37], RW: [176, 59], LD: [140, 28] }]]],
  ["Point shot", [["LW", { LW: [162, 9], LD: [143, 32] }], ["LD", { LW: [172, 14], C: [178, 36], LD: [144, 29] }], ["RD", { C: [183, 40], LD: [146, 26], RD: [150, 55] }]]],
];

/** Nobody skates further than he can between two moments. */
function reachable(steps, reach) {
  const out = [];
  steps.forEach((s, i) => {
    const q = copy(s);
    if (i) ROLES.forEach((r) => {
      const [a, b] = out[i - 1].pos[r];
      const [x, y] = q.pos[r];
      const d = Math.hypot(x - a, y - b);
      if (d > reach) q.pos[r] = [a + ((x - a) * reach) / d, b + ((y - b) * reach) / d];
    });
    out.push(q);
  });
  return out;
}

function Ice() {
  const red = { fill: "none", stroke: "#d9203a" };
  return (
    <g pointerEvents="none">
      <path d={`M ${X0} 1 H 172 A 27 27 0 0 1 199 28 V 57 A 27 27 0 0 1 172 84 H ${X0}`} fill="#fff" stroke="#15112b" strokeWidth="1" />
      <rect x="124.5" y="1" width="1" height="83" fill="#2654be" />
      <line x1="189" y1="7" x2="189" y2="78" {...red} strokeWidth="0.5" />
      <path d="M 189 36.5 H 185 A 6 6 0 0 0 185 48.5 H 189 Z" fill="#bfe0ff" stroke="#d9203a" strokeWidth="0.4" />
      <rect x="189" y="39.5" width="3.4" height="6" fill="#e8edf7" stroke="#d9203a" strokeWidth="0.6" />
      {[20.5, 64.5].map((y) => <g key={y}><circle cx="169" cy={y} r="15" {...red} strokeWidth="0.5" /><circle cx="169" cy={y} r="1" fill="#d9203a" /></g>)}
    </g>
  );
}

function Board({ steps, at, view, frame, reach, onMove, onPuck }) {
  const svg = useRef(null);
  const drag = useRef(null);
  const [held, setHeld] = useState(null);
  const now = steps[at];
  const prev = steps[at - 1];
  const run = frame != null && view;
  const f = run ? Math.min(view.puck.length - 1, frame) : view ? view.times[Math.min(at, view.times.length - 1)] : 0;
  const i = Math.floor(f);
  const mix = (t) => { const a = t[Math.min(i, t.length - 1)]; const b = t[Math.min(i + 1, t.length - 1)]; return [a[0] + (b[0] - a[0]) * (f - i), a[1] + (b[1] - a[1]) * (f - i)]; };
  const spot = (r) => (run ? mix(view.home[r]) : now.pos[r]);
  const puck = run ? mix(view.puck) : [now.pos[now.who][0] + 3.4, now.pos[now.who][1] + 2.4];
  const where = (e) => {
    const m = svg.current.getScreenCTM().inverse();
    const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(m);
    return [Math.max(126.5, Math.min(198, p.x)), Math.max(3, Math.min(82, p.y))];
  };
  const down = (r) => (e) => { if (run) return; e.preventDefault(); svg.current.setPointerCapture(e.pointerId); drag.current = { r, moved: false, x: e.clientX, y: e.clientY }; setHeld(r); };
  const move = (e) => {
    const d = drag.current;
    if (!d) return;
    if (!d.moved && Math.hypot(e.clientX - d.x, e.clientY - d.y) < 5) return;
    d.moved = true;
    onMove(d.r, where(e));
  };
  const up = () => { const d = drag.current; drag.current = null; setHeld(null); if (d && !d.moved) onPuck(d.r); };
  return (
    <svg ref={svg} className="opl-board" viewBox={`${X0} 0 78 85`} onPointerMove={move} onPointerUp={up} onPointerCancel={up} role="img" aria-label="The attacking zone. Drag a player to move him, tap him to give him the puck.">
      <Ice />
      {!run && prev ? ROLES.map((r) => <line key={r} x1={prev.pos[r][0]} y1={prev.pos[r][1]} x2={now.pos[r][0]} y2={now.pos[r][1]} stroke="#c4211b" strokeWidth="0.6" strokeDasharray="1.6 1.2" />) : null}
      {!run && prev && prev.who !== now.who ? <line x1={prev.pos[prev.who][0]} y1={prev.pos[prev.who][1]} x2={now.pos[now.who][0]} y2={now.pos[now.who][1]} stroke="#15112b" strokeWidth="0.9" /> : null}
      {held && prev ? <circle cx={prev.pos[held][0]} cy={prev.pos[held][1]} r={reach} fill="#ffd21f33" stroke="#c99a00" strokeWidth="0.4" pointerEvents="none" /> : null}
      {view ? Object.entries(view.away).map(([k, t]) => { const [x, y] = mix(t); return <g key={k} pointerEvents="none"><circle cx={x} cy={y} r="2.7" fill="#2654be" stroke="#15112b" strokeWidth="0.5" /><text x={x} y={y}>×</text></g>; }) : null}
      {ROLES.map((r) => { const [x, y] = spot(r); return (
        <g key={r} className="man" onPointerDown={down(r)}>
          <circle cx={x} cy={y} r="6" fill="transparent" />
          <circle cx={x} cy={y} r="3.6" fill="#d9203a" stroke={held === r ? "#ffd21f" : "#15112b"} strokeWidth="0.7" />
          <text x={x} y={y}>{r}</text>
        </g>); })}
      <circle cx={puck[0]} cy={puck[1]} r="1.5" fill="#15112b" stroke="#ffd21f" strokeWidth="0.5" pointerEvents="none" />
    </svg>
  );
}

function Odds({ view }) {
  const rows = [...view.passes.map((p) => [`Pass from ${p.by} to ${p.to}`, p.ok, p.ok < 0.72]), [`Shot by ${view.by} goes in`, view.shot, view.shot < 0.09]];
  return (
    <section className="opl-odds" aria-live="polite">
      <h2>{view.words}</h2>
      <p>Scores {(view.all * 100).toFixed(view.all < 0.1 ? 1 : 0)} times in 100 tries.</p>
      <ul>{rows.map(([t, v, low], i) => <li key={i} className={low ? "is-low" : ""}><span>{t}</span><i><b style={{ width: pct(v) }} /></i><strong>{pct(v)}</strong></li>)}</ul>
    </section>
  );
}

export default function PlaysDesk({ data, act, reload }) {
  const d = data.book;
  const fresh = useCallback(() => [copy(d.start), copy(d.start)], [d.start]);
  const [steps, setSteps] = useState(fresh);
  const [at, setAt] = useState(1);
  const [name, setName] = useState("");
  const [id, setId] = useState("");
  const [view, setView] = useState(null);
  const [frame, setFrame] = useState(null);
  const full = d.plays.length >= d.most && !id;

  useEffect(() => {
    let on = true;
    const t = setTimeout(async () => { const r = await act({ action: "plays", do: "try", steps }, { silent: true }); if (on && r?.view) setView(r.view); }, 160);
    return () => { on = false; clearTimeout(t); };
  }, [steps, act]);

  const running = frame != null;
  useEffect(() => {
    if (!running || !view) return undefined;
    let raf; const t0 = performance.now();
    const go = (t) => {
      const f = ((t - t0) / 1000) * view.rate;
      if (f > view.puck.length + 5) { setFrame(null); return; }
      setFrame(f); raf = requestAnimationFrame(go);
    };
    raf = requestAnimationFrame(go);
    return () => cancelAnimationFrame(raf);
  }, [running, view]);

  const change = (fn) => { setFrame(null); setSteps((s) => reachable(fn(s.map(copy)), d.reach)); };
  const load = (list, nm, pid) => { setFrame(null); setSteps(list); setAt(list.length - 1); setName(nm); setId(pid); };
  const example = (rows) => { let p = copy(d.start); return reachable(rows.map(([who, pos]) => { p = copy({ who, pos: { ...p.pos, ...pos } }); return p; }), d.reach); };
  const send = async (body) => { const r = await act({ action: "plays", ...body }); if (r?.ok) reload(); return r; };
  const save = async () => { const r = await send({ do: "save", id, name, steps }); if (r?.ok) load(fresh(), "", ""); };

  return (
    <div className="agt opl">
      <section className="agt-ask opl-top"><h2>{id ? `Change “${name || "your play"}”` : "Draw a play. Your team will skate it."}</h2><p>Drag a player to move him. Tap a player to give him the puck. The last man with the puck shoots.</p></section>
      <section className="agt-one opl-draw">
        <Board steps={steps} at={at} view={view} frame={frame} reach={d.reach} onMove={(r, p) => change((s) => { s[at].pos[r] = p; return s; })} onPuck={(r) => change((s) => { s[at].who = r; return s; })} />
        <div className="opl-side">
          <div className="opl-row">
            <h3>Moment</h3>
            {steps.map((_, i) => <button key={i} type="button" className={`opl-chip${i === at ? " is-on" : ""}`} aria-pressed={i === at} onClick={() => { setFrame(null); setAt(i); }}>{i === steps.length - 1 ? "Shot" : i + 1}</button>)}
          </div>
          <div className="opl-row">
            <button type="button" className="gmo-btn gmo-btn--go" disabled={!view} onClick={() => setFrame(0)}>Play it</button>
            {steps.length < d.steps ? <button type="button" className="gmo-btn" onClick={() => { change((s) => [...s, copy(s[s.length - 1])]); setAt(steps.length); }}>Add a moment</button> : null}
            {steps.length > 2 ? <button type="button" className="gmo-btn" onClick={() => { change((s) => s.filter((_, i) => i !== at)); setAt(Math.max(0, at - 1)); }}>Remove moment {at + 1}</button> : null}
          </div>
          {view ? <Odds view={view} /> : null}
          <div className="opl-row opl-save">
            <input aria-label="Name of the play" placeholder="Name your play" maxLength={24} value={name} onChange={(e) => setName(e.target.value)} />
            <button type="button" className="gmo-btn gmo-btn--go" disabled={!name.trim() || full} onClick={save}>{id ? "Save the change" : "Put it in the book"}</button>
          </div>
          {full ? <p>Your team can hold {d.most} plays. Throw one away first.</p> : null}
          {view?.tips.map((t) => <p key={t} className="opl-tip">{t}</p>)}
          <div className="opl-row"><h3>Start from</h3>
            <button type="button" className="gmo-btn" onClick={() => load(fresh(), "", "")}>Nothing</button>
            {EXAMPLES.map(([n, rows]) => <button key={n} type="button" className="gmo-btn" onClick={() => load(example(rows), "", "")}>{n}</button>)}
          </div>
        </div>
      </section>
      <section className="agt-one">
        <h2>Your book, {d.plays.length} of {d.most}</h2>
        {d.plays.length ? (
          <ul className="opl-list">{d.plays.map((p) => (
            <li key={p.id} className={p.on ? "" : "is-off"}>
              <span><b>{p.name}</b>{p.words}. {!p.on ? "Resting." : p.left ? `Your team needs ${p.left} more ${p.left === 1 ? "game" : "games"} to learn it.` : `Worth about ${p.help} goals a season. Other clubs know ${p.seen}% of it.`}{p.ran ? ` You saw it ${p.ran} ${p.ran === 1 ? "time" : "times"} live, ${p.goals} ${p.goals === 1 ? "goal" : "goals"}.` : ""}</span>
              <div className="opl-row">
                <button type="button" className="gmo-btn" onClick={() => { load(p.steps.map(copy), p.name, p.id); window.scrollTo({ top: 0 }); }}>Change</button>
                <button type="button" className="gmo-btn" onClick={() => send({ do: "rest", id: p.id })}>{p.on ? "Rest it" : "Use it"}</button>
                <button type="button" className="gmo-btn" onClick={() => { if (id === p.id) load(fresh(), "", ""); send({ do: "drop", id: p.id }); }}>Throw away</button>
              </div>
            </li>))}
          </ul>
        ) : <p>Empty. A good play gives your team a few more goals a season, and you see it on the ice in live games. Other clubs learn it over time, so draw new ones.</p>}
      </section>
    </div>
  );
}
