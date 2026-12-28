import React, { useLayoutEffect, useRef, useState } from "react";
import { TeamLogoMark } from "../../screens/statsCentral/cells";

/* GM Office, "The long view": where every club finished in every season, and the time capsule (backend: services/long_view.py). */

const ROW = 24;
const INK = ["#ffffff", "#4cc3ff", "#ff7a6b", "#7ee08a"];
const nth = (n) => `${n}${n % 100 >= 10 && n % 100 <= 20 ? "th" : { 1: "st", 2: "nd", 3: "rd" }[n % 10] || "th"}`;
const Mark = ({ c }) => <TeamLogoMark team={{ team_id: c.id, id: c.id, abbreviation: c.abbr, abbr: c.abbr, name: c.name }} size="table" />;

function Chart({ d }) {
  const mine = d.clubs.find((c) => c.mine);
  const [pick, setPick] = useState(() => [...new Set([mine?.id, d.stories[0]?.id].filter(Boolean))]);
  const n = d.years.length;
  const box = useRef(null);
  const [room, setRoom] = useState(760);
  useLayoutEffect(() => {
    const fit = () => box.current && setRoom(box.current.clientWidth);
    fit();
    window.addEventListener("resize", fit);
    return () => window.removeEventListener("resize", fit);
  }, []);
  if (!n) return <section className="agt-one"><h2>Every club, every season</h2><p>The chart starts after your first ten games. Come back in a few weeks.</p></section>;
  const flip = (id) => setPick((p) => (p.includes(id) ? p.filter((x) => x !== id) : [...p, id].slice(-4)));
  const step = Math.max(64, (room - 72) / Math.max(1, n - 1));
  const W = Math.max(1, n - 1) * step + 72;
  const H = d.clubs.length * ROW;
  const x = (i) => (n === 1 ? W / 2 : 36 + i * step);
  const y = (r) => (r - 0.5) * ROW;
  const ink = (id) => INK[pick.indexOf(id)];
  const path = (c) => c.ranks.map((r, i) => (r ? `${i && c.ranks[i - 1] ? "L" : "M"}${x(i)} ${y(r)}` : "")).join(" ");
  const last = [...d.clubs].sort((a, b) => (a.ranks[n - 1] || 99) - (b.ranks[n - 1] || 99));
  const cupAt = (c, i) => c.cups.includes(d.years[i].y) && d.years[i].label !== "Now";
  return (
    <section className="agt-one lng-chart">
      <header><h2>Every club, every season</h2><p>First place is on top. A <i className="lng-cup" /> gold dot is a Cup. Click a club to follow its line.</p></header>
      {d.stories.length ? <ul className="lng-stories">{d.stories.map((t) => { const c = d.clubs.find((k) => k.id === t.id); return (
        <li key={t.title}><button type="button" aria-pressed={pick.includes(t.id)} onClick={() => flip(t.id)}><Mark c={c} /><span><small>{t.title}</small><b>{c.name}</b>{t.text}</span></button></li>); })}</ul> : null}
      <div className="lng-board">
        <ol className="lng-ranks">{last.map((c, i) => <li key={c.id}>{i + 1}</li>)}</ol>
        <div className="lng-scroll" ref={box}>
          <svg viewBox={`0 0 ${W} ${H + 30}`} width={W} height={H + 30} role="img" aria-label="League rank of every club by season">
            {d.years.map((t, i) => <g key={t.label}><line x1={x(i)} x2={x(i)} y1="0" y2={H} className="lng-tick" /><text x={x(i)} y={H + 21} textAnchor="middle">{t.label}</text></g>)}
            {d.clubs.filter((c) => !pick.includes(c.id)).map((c) => <path key={c.id} d={path(c)} className="lng-line" />)}
            {d.clubs.filter((c) => pick.includes(c.id)).map((c) => <path key={c.id} d={path(c)} className="lng-line is-on" style={{ stroke: ink(c.id) }} />)}
            {d.clubs.map((c) => c.ranks.map((r, i) => (r && (cupAt(c, i) || pick.includes(c.id)) ? <circle key={`${c.id}${i}`} cx={x(i)} cy={y(r)} r={cupAt(c, i) ? 8 : 5} className={cupAt(c, i) ? "is-cup" : ""} style={cupAt(c, i) ? null : { fill: ink(c.id) }}><title>{`${c.name}, ${d.years[i].label}: ${nth(r)}`}</title></circle> : null)))}
          </svg>
        </div>
        <ul className="lng-clubs">{last.map((c) => (
          <li key={c.id}><button type="button" aria-pressed={pick.includes(c.id)} aria-label={c.name} style={pick.includes(c.id) ? { background: ink(c.id), color: "#15112b" } : null} onClick={() => flip(c.id)}><Mark c={c} /><b>{c.abbr}</b></button></li>))}</ul>
      </div>
      {pick.length ? (
        <ul className="lng-facts">{pick.map((id) => { const c = d.clubs.find((k) => k.id === id); const done = d.years.filter((t) => t.label !== "Now").length; return (
          <li key={id}><h3><i style={{ background: ink(id) }} />{c.name}</h3>
            {[["Cups", c.cups.length], ["Finals lost", c.finals], ["Playoffs", `${c.playoffs} of ${done}`], ["Best", c.best ? nth(c.best) : "None yet"], ["Worst", c.worst ? nth(c.worst) : "None yet"]].map(([k, v]) => <p key={k}><small>{k}</small><b>{v}</b></p>)}</li>); })}</ul>) : null}
    </section>
  );
}

function Men({ rows, on, flip, Face }) {
  return <ul className="lng-men">{rows.map((p) => (
    <li key={p.id}><button type="button" aria-pressed={on.includes(p.id)} onClick={() => flip(p.id)}><Face p={p} size="sm" /><b>{p.name}</b><span>{p.pos}, {p.age}</span><strong>{p.ovr}</strong></button></li>))}</ul>;
}

function Seal({ d, go, Face }) {
  const [at, setAt] = useState(-1);
  const [a, setA] = useState({ best: "", stay: [], cups: null, club: "", years: 3, note: "" });
  const put = (k, v, next = true) => { setA((o) => ({ ...o, [k]: v })); if (next) setAt((i) => i + 1); };
  const others = d.chart.clubs.filter((c) => !c.mine).sort((p, q) => p.name.localeCompare(q.name));
  if (at < 0) return (
    <section className="agt-one lng-cap">
      <div><h2>Seal a time capsule</h2><p>Five guesses about your club, and a list of the men you have today. Nobody can open it for years. Then you see who was right, and where everybody went.</p></div>
      <button type="button" className="gmo-btn gmo-btn--go" onClick={() => setAt(0)}>Start</button>
    </section>);
  const ask = ["Who will be your best player?", `Name ${d.keep} men who will still be here`, "How many Cups will you win?", "Which other club will be the strongest?", "When does it open?"][at];
  return (
    <section className="agt-one lng-ask">
      <header><small>{at + 1} of 5</small><h2>{ask}</h2>{at ? <button type="button" className="gmo-btn" onClick={() => setAt(at - 1)}>Back</button> : null}</header>
      {at === 0 ? <Men rows={d.picks} on={[a.best]} flip={(id) => put("best", id)} Face={Face} /> : null}
      {at === 1 ? <><Men rows={d.picks} on={a.stay} flip={(id) => put("stay", a.stay.includes(id) ? a.stay.filter((x) => x !== id) : [...a.stay, id].slice(-d.keep), false)} Face={Face} />
        <button type="button" className="gmo-btn gmo-btn--go" disabled={a.stay.length !== d.keep} onClick={() => setAt(2)}>{a.stay.length === d.keep ? "Next" : `Pick ${d.keep - a.stay.length} more`}</button></> : null}
      {at === 2 ? <div className="lng-big">{["None", "One", "Two", "Three or more"].map((t, i) => <button key={t} type="button" className="gmo-btn" onClick={() => put("cups", i)}>{t}</button>)}</div> : null}
      {at === 3 ? <ul className="lng-pickclub">{others.map((c) => <li key={c.id}><button type="button" aria-pressed={a.club === c.id} onClick={() => put("club", c.id)}><Mark c={c} />{c.name}</button></li>)}</ul> : null}
      {at === 4 ? (
        <div className="lng-end">
          <div className="lng-big">{d.years.map((v) => <button key={v} type="button" className={`gmo-btn${a.years === v ? " gmo-btn--go" : ""}`} aria-pressed={a.years === v} onClick={() => put("years", v, false)}>In {v} years</button>)}</div>
          <label>A line to yourself, if you like<textarea rows={2} maxLength={240} value={a.note} onChange={(e) => put("note", e.target.value, false)} /></label>
          <button type="button" className="gmo-btn gmo-btn--go" onClick={() => go({ do: "seal", ...a })}>Seal it</button>
        </div>) : null}
    </section>
  );
}

function Opened({ o, Face }) {
  return (
    <section className="agt-one lng-open">
      <h2>Sealed in {o.season}, opened in {o.opened}</h2>
      {o.note ? <blockquote>{o.note}</blockquote> : null}
      <div className="lng-checks"><strong>{o.right}<small>of {o.checks.length} right</small></strong>
        <ul>{o.checks.map((c, i) => <li key={i} className={c.ok ? "is-ok" : "is-no"}><span>{c.q}</span><b>{c.said}</b><em>{c.ok ? "Right" : `It was ${c.was}`}</em></li>)}</ul></div>
      <h3>Where they are now</h3>
      <ul className="lng-now">{o.men.map((m) => (
        <li key={m.id} className={m.where === "Still here" ? "is-here" : ""}><Face p={m} size="sm" /><div><b>{m.name}</b><span>{m.where}</span></div><strong>{m.ovr}{m.now !== null ? <i className={m.now >= m.ovr ? "is-up" : "is-down"}>{m.now}</i> : null}</strong></li>))}</ul>
    </section>
  );
}

export default function LongDesk({ data, act, reload, Face }) {
  const d = data.long;
  const go = async (body) => { const r = await act({ action: "long", ...body }); if (r?.ok) reload(); };
  return (
    <div className="agt lng">
      {d.opened.length && d.opened[0].opened === d.season ? <Opened o={d.opened[0]} Face={Face} /> : null}
      <Chart d={d.chart} />
      {d.sealed ? <section className="agt-one lng-cap is-shut"><div><h2>Your time capsule is shut</h2><p>Five guesses and {d.sealed.men} men are inside. Sealed in {d.sealed.season}.</p></div><strong>Opens in {d.sealed.opens}</strong></section>
        : <Seal d={d} go={go} Face={Face} />}
      {d.opened.filter((o) => o.opened !== d.season).map((o) => <Opened key={o.season} o={o} Face={Face} />)}
    </div>
  );
}
