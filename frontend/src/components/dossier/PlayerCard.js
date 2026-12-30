import React, { useEffect, useState } from "react";
import { api } from "../../services/api";
import { Tabs } from "../kit";
import "./PlayerCard.css";

const cash = (v) => `$${Number(v).toFixed(2).replace(/0$/, "")}M`;

/** Three colours and no more: red is bad, light blue is fine, navy is good. */
export const grade = (pct) => (pct == null ? "is-none" : pct >= 70 ? "is-good" : pct >= 40 ? "is-mid" : "is-bad");

const clock = (m) => `${Math.floor(m)}:${String(Math.round((m % 1) * 60) % 60).padStart(2, "0")}`;
function show(v, as) {
  if (as === "%") return `${v.toFixed(1)}%`;
  if (as === "t") return clock(v);
  if (as === "s") return v.toFixed(3).replace(/^0/, "");
  if (as === "+") return `${v > 0 ? "+" : ""}${v.toFixed(1)}`;
  if (as === "+2") return `${v > 0 ? "+" : ""}${v.toFixed(2)}`;
  return v.toFixed(Number(as));
}

/** What the gap between his play and his pay means, in a few words. */
export function verdict(v) {
  if (v.extra == null) return ["Not signed", "is-mid"];
  if (v.entry) return [v.extra >= 3 ? "Steal on his entry deal" : "On his entry deal", v.extra >= 0.5 ? "is-good" : "is-mid"];
  const gap = `$${Math.abs(v.extra).toFixed(1)}M`;
  if (v.extra >= 0.8) return [`${v.extra >= 4 ? "Huge bargain" : "Bargain"}: ${gap} a year`, "is-good"];
  if (v.extra <= -0.8) return [`${v.extra <= -4 ? "Badly overpaid" : "Overpaid"}: ${gap} a year`, "is-bad"];
  return ["Paid about right", "is-mid"];
}

function Lines({ rows, goalie }) {
  const W = 520, H = 210, L = 44, R = 96, T = 14, B = 32;
  const x = (i) => L + (i * (W - L - R)) / Math.max(1, rows.length - 1);
  const y = (v) => T + ((100 - v) * (H - T - B)) / 100;
  const sets = [["top", "Overall", "#14245e"], ...(goalie ? [] : [["off", "Offence", "#2f9fe6"], ["def", "Defence", "#7a7391"]])];
  // the names at the line ends must not sit on each other
  const ends = sets.map(([k]) => [k, y(rows[rows.length - 1][k] ?? 50)]).sort((a, b) => a[1] - b[1]);
  ends.forEach((e, i) => { if (i) e[1] = Math.max(e[1], ends[i - 1][1] + 19); });
  const over = ends[ends.length - 1][1] - (H - B);
  if (over > 0) ends.forEach((e) => { e[1] -= over; });
  const at = Object.fromEntries(ends);
  return (
    <svg className="pcd-lines" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={rows.map((r) => `${r.label}: ${r.top}%`).join(", ")}>
      {[0, 25, 50, 75, 100].map((v) => <g key={v}><line x1={L} x2={W - R} y1={y(v)} y2={y(v)} stroke="#d6cfba" strokeWidth="2" /><text x={L - 8} y={y(v) + 5} textAnchor="end">{v}%</text></g>)}
      {rows.map((r, i) => <text key={r.label} x={x(i)} y={H - 6} textAnchor="middle">{r.label}</text>)}
      {[...sets].reverse().map(([k, name, c]) => {
        const pts = rows.map((r, i) => [x(i), r[k]]).filter((p) => p[1] != null);
        return (
          <g key={k}>
            <polyline points={pts.map((p) => `${p[0]},${y(p[1])}`).join(" ")} fill="none" stroke={c} strokeWidth={k === "top" ? 5 : 3} />
            {pts.map((p) => <rect key={p[0]} x={p[0] - 5} y={y(p[1]) - 5} width="10" height="10" fill={c} />)}
            <text x={W - R + 12} y={at[k] + 5} fill={c} className="is-name">{name}</text>
          </g>
        );
      })}
    </svg>
  );
}

/** The value card: percentiles at his position, the wins they add up to, and what that is worth next to what he is paid. */
export default function PlayerCard({ playerId, revision, children }) {
  const [state, setState] = useState({ data: null, error: false });
  const [view, setView] = useState("avg");
  useEffect(() => {
    if (!playerId) return undefined;
    let live = true;
    setState({ data: null, error: false });
    api.get(`/api/franchise/player/${encodeURIComponent(playerId)}/card`)
      .then(({ data }) => live && setState({ data, error: false }))
      .catch(() => live && setState({ data: null, error: true }));
    return () => { live = false; };
  }, [playerId, revision]);
  const d = state.data;
  if (state.error || (d && !d.found)) return children || null;
  if (!d) return <p className="dk-none">Loading value card</p>;
  const v = d.views[view] || d.views.avg;
  const [word, tone] = verdict(v);
  const goalie = v.one === "goalie";
  const many = d.history.length > 1;
  const note = v.short ? `Only ${v.gp} game${v.gp === 1 ? "" : "s"}, so do not trust this yet.` : `Ranked against ${v.peers} ${v.word}.`;
  const most = Math.max(1, ...v.sum.map((x) => Math.abs(x.goals)));
  return (
    <section className="pcd" key={view}>
      <header className="pf-head">
        <h3>Value card</h3>
        {d.views.avg?.seasons > 1 && d.views.now ? <Tabs label="Seasons" value={view} onChange={setView} items={[["avg", `Last ${d.views.avg.seasons} seasons`], ["now", "This season"]]} /> : null}
      </header>
      <dl className={`pcd-top${goalie ? " is-goalie" : ""}`}>
        <div className={grade(v.top)}><dd>{v.top}<small>%</small></dd><dt>Percentile</dt></div>
        <div className={grade(v.top)}><dd>{v.wins.toFixed(1)}</dd><dt>WAR</dt></div>
        {v.ends.map((e) => <div key={e.key} className={grade(e.pct)}><dd>{e.wins.toFixed(1)}</dd><dt>{e.label}-WAR</dt></div>)}
      </dl>
      <ul className={`pcd-tiles${goalie ? " is-goalie" : ""}`}>
        {v.tiles.map((t) => (
          <li key={t.key} className={grade(t.pct)} title={t.what}>
            <strong>{t.pct == null ? "–" : <>{t.pct}<small>%</small></>}</strong>
            <span>{t.label}</span>
            <i aria-hidden="true"><b style={{ width: `${t.pct || 0}%` }} /></i>
          </li>
        ))}
      </ul>
      <dl className="pcd-money">
        <div className="is-role"><dt>Role</dt><dd>{v.job}</dd></div>
        <div><dt>Plays like</dt><dd>{cash(v.worth)}</dd></div>
        <div><dt>Paid</dt><dd>{v.paid == null ? "–" : cash(v.paid)}</dd></div>
        <div className={tone}><dt>Verdict</dt><dd>{word}</dd></div>
      </dl>
      <div className={`pf-cols is-even${many ? "" : " is-one"}`}>
        <div>
          <h4>WAR breakdown</h4>
          <p className="dk-soft">Goals a season next to the average {v.one}. Six goals is one win.{many ? "" : ` ${note}`}</p>
          <ul className="pcd-sum">
            {v.sum.map((x) => (
              <li key={x.key} title={x.short} className={x.goals < 0 ? "is-down" : ""}>
                <span>{x.label}</span>
                <i aria-hidden="true"><b style={{ width: `${(Math.abs(x.goals) / most) * 50}%` }} /></i>
                <strong>{x.goals > 0 ? "+" : ""}{x.goals.toFixed(1)}</strong>
              </li>
            ))}
          </ul>
        </div>
        {many ? <div>
          <h4>Seasons</h4>
          <Lines rows={d.history} goalie={goalie} />
          <p className="dk-soft">{note}</p>
        </div> : null}
      </div>
      <div>
        <h4>Numbers</h4>
        <p className="dk-soft">{goalie ? "Next to the average goalie." : `Per hour, next to the average ${v.one}.`}</p>
        <ul className="pcd-nums">
          {v.numbers.map((n) => (
            <li key={n.key} className={grade(n.pct)}>
              <span>{n.label}</span>
              <strong>{show(n.value, n.as)}</strong>
              <em>Avg {show(n.avg, n.as)}</em>
              <i aria-hidden="true"><b style={{ width: `${n.pct}%` }} /></i>
            </li>
          ))}
        </ul>
      </div>
    </section>
  );
}
