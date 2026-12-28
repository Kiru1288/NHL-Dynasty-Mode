import React, { useState } from "react";

/* GM Office, "Season machine": 2,000 runs of the rest of the season, and what a trade or an injury would change (backend: services/season_machine.py). */

const day = (iso) => { const d = new Date(`${iso}T12:00:00`); return Number.isNaN(d.getTime()) ? "" : d.toLocaleDateString("en-US", { weekday: "short", month: "short", day: "numeric" }); };
const pc = (v) => (v > 0 && v < 1 ? "<1%" : v > 99 && v < 100 ? ">99%" : `${Math.round(v)}%`);
const cupPc = (v) => (v > 0 && v < 0.1 ? "<0.1%" : `${v < 10 ? v : Math.round(v)}%`);
const says = (v) => (v >= 97 ? "You are in" : v >= 75 ? "You should make it" : v >= 55 ? "More likely in than out" : v >= 45 ? "A coin flip" : v >= 20 ? "You need a run" : v >= 4 ? "It is a long shot" : "It is almost over");

function Bars({ d }) {
  const top = Math.max(...d.hist.map((b) => b.n), 1);
  return (
    <figure className="sm-hist">
      <div>
        {d.hist.map((b) => (
          <span key={b.from} className={b.in ? "is-in" : ""} title={`${b.from} to ${b.from + 3} points: ${b.n} of ${d.runs} runs`}><i style={{ height: `${Math.max(2, (100 * b.n) / top)}%` }} /><small>{b.from % 8 === 0 ? b.from : ""}</small></span>
        ))}
      </div>
      <figcaption>Your points at the end, in {d.runs.toLocaleString("en-US")} runs. <b>Green is good enough.</b></figcaption>
    </figure>
  );
}

function Line({ pts }) {
  const W = 600, H = 130;
  const x0 = pts[0][0], x1 = pts[pts.length - 1][0];
  const at = (p) => [12 + ((p[0] - x0) / Math.max(1, x1 - x0)) * (W - 24), 10 + (1 - p[1] / 100) * (H - 20)];
  const last = at(pts[pts.length - 1]);
  return (
    <svg className="sm-line" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Playoff chance week by week, now ${pts[pts.length - 1][1]} percent`}>
      {[0, 50, 100].map((v) => <line key={v} x1="0" x2={W} y1={10 + (1 - v / 100) * (H - 20)} y2={10 + (1 - v / 100) * (H - 20)} stroke="#c9c7da" strokeWidth="2" strokeDasharray={v === 50 ? "6 6" : ""} />)}
      <polyline points={pts.map((p) => at(p).join(",")).join(" ")} fill="none" stroke="#3657ff" strokeWidth="5" strokeLinejoin="round" />
      <circle cx={last[0]} cy={last[1]} r="8" fill="#3657ff" stroke="#15112b" strokeWidth="3" />
    </svg>
  );
}

function Pick({ label, men, value, onAdd, onDrop, empty, children }) {
  return (
    <div className="sm-pick">
      <h4>{label}</h4>
      {children}
      <select aria-label={label} value="" disabled={!men.length} onChange={(e) => onAdd(e.target.value)}>
        <option value="">{men.length ? "Add a player" : empty}</option>
        {men.filter((m) => !value.includes(m.id)).map((m) => <option key={m.id} value={m.id}>{m.name}, {m.pos}, {m.ovr}</option>)}
      </select>
      {value.length ? <ul>{value.map((id) => { const m = men.find((q) => q.id === id); return <li key={id}><button type="button" onClick={() => onDrop(id)} aria-label={`Remove ${m?.name || "player"}`}>{m?.name || "Player"}, {m?.ovr} ✕</button></li>; })}</ul> : null}
    </div>
  );
}

export default function SeasonMachine({ data, act, setTeam }) {
  const d = data.machine;
  const [give, setGive] = useState([]);
  const [get, setGet] = useState([]);
  const [hurt, setHurt] = useState([]);
  const [res, setRes] = useState(null);
  const [busy, setBusy] = useState(false);
  const [all, setAll] = useState(false);
  if (!d.on) return <div className="agt sm"><section className="agt-one"><h2>The machine is off</h2><p>It runs from September to the last game of the season.</p></section></div>;
  const m = d.me;
  const change = (set) => (v) => { setRes(null); set(v); };
  const add = (list, set) => (id) => id && change(set)([...list, id]);
  const drop = (list, set) => (id) => change(set)(list.filter((x) => x !== id));
  const run = async () => {
    setBusy(true);
    const r = await act({ action: "machine", give, get, hurt }, { silent: true });
    setBusy(false);
    if (r?.ok) setRes(r.result);
  };
  const conf = d.clubs.filter((c) => c.conf === d.conf).sort((a, b) => b.in - a.in || b.pts - a.pts);
  const shown = all ? conf : conf.filter((c, i) => i < 10 || c.mine);
  const diff = res ? Math.round(res.in[1]) - Math.round(res.in[0]) : 0;
  const swing = (g) => Math.abs(g.win - g.lose);
  const big = d.own.length ? [...d.own].sort((a, b) => swing(b) - swing(a))[0] : null;
  return (
    <div className="agt sm">
      <section className="agt-one sm-top">
        <div className="sm-now">
          <h2>{says(m.in)}</h2>
          <p><strong>{pc(m.in)}</strong><span>chance to make the playoffs</span></p>
          <dl>
            <div><dt>Win the Cup</dt><dd>{cupPc(m.cup)}</dd></div>
            <div><dt>Likely finish</dt><dd>{m.pts}<small>points</small></dd></div>
            {d.need ? <div><dt>You need about</dt><dd>{d.need}<small>points</small></dd></div> : null}
          </dl>
        </div>
        <Bars d={d} />
      </section>

      <div className="sm-two">
        <div>
        <section className="agt-one">
          <h3>Your next games</h3>
          {d.own.length ? (
            <ul className="sm-games">
              {d.own.map((g) => (
                <li key={g.day} className={big && g === big && swing(g) >= 5 ? "is-big" : ""}>
                  <span><b>{g.mine_home ? `${g.away} at home` : `At ${g.home}`}</b>{day(g.iso)}. {g.p} in 100 to win it</span>
                  <em><small>Win</small>{g.win}%</em>
                  <em><small>Lose</small>{g.lose}%</em>
                </li>
              ))}
            </ul>
          ) : <p>No games left.</p>}
          <p className="ppl-tip">Win and Lose show your playoff chance after that game.</p>
          {d.root.length ? (
            <>
              <h3>Who to cheer for {d.root.length > 1 ? "this week" : "next"}</h3>
              <ul className="sm-root">{d.root.map((g) => <li key={g.home + g.away}><strong>+{g.gain}%</strong><span>if the <b>{g.club}</b> beat the {g.over}</span></li>)}</ul>
            </>
          ) : null}
        </section>
        <section className="agt-one">
          <h3>Where the {d.conf} clubs end up</h3>
          <table className="sm-clubs">
            <thead><tr><th>Club</th><th>Now</th><th>End</th><th>Playoffs</th><th>Cup</th></tr></thead>
            <tbody>{shown.map((c) => <tr key={c.id} className={c.mine ? "is-mine" : ""}><th>{c.name}</th><td>{c.now}</td><td>{c.pts}</td><td><i style={{ width: `${c.in}%` }} /><b>{pc(c.in)}</b></td><td>{cupPc(c.cup)}</td></tr>)}</tbody>
          </table>
          {conf.length > shown.length || all ? <button type="button" className="gmo-btn" onClick={() => setAll(!all)}>{all ? "Show fewer" : "Show everyone"}</button> : null}
        </section>
        </div>
        <div>
        <section className="agt-one sm-if">
          <h3>What if?</h3>
          <p>Try a trade or an injury. Nothing happens in your season.</p>
          <div className="sm-picks">
            <Pick label="You get" men={d.their} value={get} empty="Choose a club first" onAdd={add(get, setGet)} onDrop={drop(get, setGet)}>
              <select aria-label="Club to trade with" value={d.their_id} onChange={(e) => { setGet([]); setRes(null); setTeam(e.target.value); }}>
                <option value="">Choose a club</option>
                {[...d.clubs].filter((c) => !c.mine).sort((a, b) => a.name.localeCompare(b.name)).map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
              </select>
            </Pick>
            <Pick label="You give" men={d.men.filter((x) => !hurt.includes(x.id))} value={give} onAdd={add(give, setGive)} onDrop={drop(give, setGive)} />
            <Pick label="Hurt for the season" men={d.men.filter((x) => !give.includes(x.id))} value={hurt} onAdd={add(hurt, setHurt)} onDrop={drop(hurt, setHurt)} />
          </div>
          <button type="button" className="gmo-btn gmo-btn--go" disabled={busy || !(give.length + get.length + hurt.length)} onClick={run}>{busy ? "Playing 2,000 seasons" : "Play it 2,000 times"}</button>
          {res ? (
            <div className={`sm-res is-${diff >= 2 ? "up" : diff <= -2 ? "down" : "even"}`} role="status">
              <h3>{diff >= 2 ? `${diff} points better` : diff <= -2 ? `${-diff} points worse` : "Almost no difference"}</h3>
              <p>{res.text}.</p>
              <table>
                <thead><tr><th> </th><th>Now</th><th>Then</th></tr></thead>
                <tbody>
                  <tr><th>Playoffs</th><td>{pc(res.in[0])}</td><td>{pc(res.in[1])}</td></tr>
                  <tr><th>Win the Cup</th><td>{cupPc(res.cup[0])}</td><td>{cupPc(res.cup[1])}</td></tr>
                  <tr><th>Points</th><td>{res.pts[0]}</td><td>{res.pts[1]}</td></tr>
                </tbody>
              </table>
            </div>
          ) : null}
        </section>
        {d.line.length > 1 ? <section className="agt-one"><h3>Your chance, week by week</h3><Line pts={d.line} /><p>From {d.line[0][1]}% at the start to {d.line[d.line.length - 1][1]}% in the last check. Best {Math.max(...d.line.map((p) => p[1]))}%, worst {Math.min(...d.line.map((p) => p[1]))}%.</p></section> : null}
        </div>
      </div>
    </div>
  );
}
