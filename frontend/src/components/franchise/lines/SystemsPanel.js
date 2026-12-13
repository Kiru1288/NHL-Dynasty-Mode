import React, { useEffect, useMemo, useState } from "react";
import { getFranchiseSystems, getSystemOption, getSystemsLineFit, setFranchiseSystem } from "../../../services/franchiseService";
import { useGameUI } from "../../../game/GameUIContext";
import { SCREENS } from "../../../game/constants";

/**
 * Strategy board → Systems hub. Categories include forecheck, neutral
 * zone, D-zone, breakout, entries, O-zone, D activation, shots, physical, tempo, PP, PK.
 * an option carousel per category with its real stat impact for this roster, your fits
 * (with the skills behind them and what each player has learned), the league's best fits,
 * and what the system has actually done to your numbers since you switched.
 * Backend: services/systems_service.py, engine: systems/tactics.py + playbook.py.
 */

function tone(v) {
  if (v == null) return "";
  if (v >= 70) return "is-good";
  if (v >= 55) return "is-ok";
  if (v >= 45) return "is-meh";
  return "is-bad";
}

function FitPill({ v, grade }) {
  return <b className={`sys-fit ${tone(v)}`} title={v != null ? `Fit ${v}` : ""}>{grade || v || "—"}</b>;
}

/** Effects read as hockey, not coefficients; the exact number is on hover and in "Exact numbers". */
function effectWord(pct) {
  const a = Math.abs(Number(pct) || 0);
  return a >= 12 ? "a lot" : a >= 5 ? "noticeably" : "slightly";
}
function Chip({ c, exact = false }) {
  const sign = c.pct > 0 ? "+" : "";
  if (exact) return <span className={`syh-chip is-${c.tone}`}>{sign}{c.pct}% {c.label}</span>;
  const dir = c.pct > 0 ? "▲" : c.pct < 0 ? "▼" : "•";
  return <span className={`syh-chip is-${c.tone}`} title={`${sign}${c.pct}% vs a league-average club`}>{dir} {c.label} <i>{effectWord(c.pct)}</i></span>;
}

function LearnBar({ v, max }) {
  const pct = Math.max(0, Math.min(100, ((v || 0) / (max || 8)) * 100));
  return (
    <span className="syh-learn" title={`Learned +${(v || 0).toFixed(1)} of +${max || 8}`}>
      <i style={{ width: `${pct}%` }} />
    </span>
  );
}

const sgn = (v, d = 1) => (v == null ? "—" : `${v > 0 ? "+" : ""}${Number(v).toFixed(d)}`);
const pct3 = (v) => (v == null ? "—" : `.${String(Math.round(v * 1000)).padStart(3, "0")}`);
function verdict(p) {
  if (!p) return "";
  const pts = p.season_points || 0;
  if (pts >= 3) return "A real edge for this roster";
  if (pts >= 1) return "A small edge";
  if (pts > -1) return "Close to a wash";
  if (pts > -3) return "Costs you a little";
  return "Works against this roster";
}

/** Scoresheet terms for one option: goals, attempts, PIM per game and points over a season. */
function Scoresheet({ p, compact = false }) {
  if (!p) return null;
  const tone = (v, good) => (v == null || Math.abs(v) < 0.005 ? "" : (v > 0) === good ? "is-up" : "is-down");
  if (compact) {
    return <div className="syh-score syh-score--compact">
      <span className={tone(p.diff_pg, true)}><b>{sgn(p.diff_pg, 2)}</b> goal diff / gm</span>
      <span className={tone(p.season_points, true)}><b>{sgn(p.season_points, 1)}</b> pts / season</span>
    </div>;
  }
  return <div className="syh-score">
    <span className={tone(p.gf_pg, true)}><b>{sgn(p.gf_pg, 2)}</b>Goals for / gm</span>
    <span className={tone(p.ga_pg, false)}><b>{sgn(p.ga_pg, 2)}</b>Goals against / gm</span>
    <span className={tone(p.attempts_for, true)}><b>{sgn(p.attempts_for, 1)}</b>Attempts for / gm</span>
    <span className={tone(p.attempts_against, false)}><b>{sgn(p.attempts_against, 1)}</b>Attempts against / gm</span>
    <span className={tone(p.pim_pg, false)}><b>{sgn(p.pim_pg, 1)}</b>PIM / gm</span>
    <span className={`is-big ${tone(p.season_points, true)}`}><b>{sgn(p.season_points, 1)}</b>Points over 82 ({sgn(p.season_goal_diff, 0)} GD)</span>
  </div>;
}

const STAT_ROWS = [
  ["gf", "Goals for"], ["ga", "Goals against"], ["sog", "Shots"], ["cf_pct", "CF%"], ["xgf_pct", "xGF%"],
  ["hits", "Hits"], ["blk", "Blocks"], ["pim", "PIM"], ["ppg", "PP goals"],
];
const LOWER_BETTER = new Set(["ga", "pim"]);

export default function SystemsPanel({ lineState, playerMap }) {
  const { setScreen, setPendingTradeSeed } = useGameUI();
  const [data, setData] = useState(null);
  const [catIdx, setCatIdx] = useState(0);
  const [optIdx, setOptIdx] = useState(0);
  const [detail, setDetail] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [openRow, setOpenRow] = useState("");
  const [unitKey, setUnitKey] = useState("");
  const [fit, setFit] = useState(null);
  const [fitBusy, setFitBusy] = useState(false);

  useEffect(() => {
    let live = true;
    getFranchiseSystems()
      .then((d) => live && setData(d))
      .catch((e) => live && setError(e?.message || "Couldn't load systems."));
    return () => { live = false; };
  }, []);

  const cats = data?.categories || [];
  const c = cats[catIdx] || null;
  const opts = c?.options || [];
  const focus = opts[optIdx] || null;

  // When the category changes, focus its selected option.
  useEffect(() => {
    if (!c) return;
    const i = Math.max(0, opts.findIndex((o) => o.key === c.selected));
    setOptIdx(i);
    setOpenRow("");
  }, [catIdx, c?.key]); // eslint-disable-line react-hooks/exhaustive-deps

  // Preview the focused option (fits with skill breakdown + league best).
  useEffect(() => {
    if (!c || !focus) return undefined;
    let live = true;
    setDetail(null);
    getSystemOption(c.key, focus.key)
      .then((d) => live && setDetail(d))
      .catch(() => live && setDetail({ ok: false }));
    return () => { live = false; };
  }, [c?.key, focus?.key, data]); // eslint-disable-line react-hooks/exhaustive-deps

  const units = useMemo(() => {
    const out = [];
    for (const [group, list] of [["forwards", lineState?.forwards || []], ["defense", lineState?.defense || []]]) {
      (list || []).forEach((line, i) => {
        const ids = Object.values(line?.slots || {}).map((x) => String(x || "")).filter(Boolean);
        const names = ids.map((id) => playerMap?.[id]?.name || playerMap?.[id]?.player_name || "?");
        out.push({ key: `${group}:${i}`, group, i, ids, label: `${group === "forwards" ? `Line ${i + 1}` : `Pair ${i + 1}`}: ${names.join(" · ")}` });
      });
    }
    return out;
  }, [lineState, playerMap]);

  const runSystem = async () => {
    if (!c || !focus) return;
    setBusy(true);
    setError("");
    try {
      setData(await setFranchiseSystem(c.key, focus.key));
    } catch (e) {
      setError(e?.message || "Couldn't change the system.");
    } finally {
      setBusy(false);
    }
  };

  const findFits = async (uk, dropId = "") => {
    const u = units.find((x) => x.key === uk);
    setUnitKey(uk);
    if (!u) return;
    const keep = u.ids.filter((id) => id !== dropId);
    setFitBusy(true);
    setFit(null);
    try {
      const res = await getSystemsLineFit(keep, u.group === "defense" ? "def" : "fwd");
      setFit({ ...res, replacing: dropId ? playerMap?.[dropId]?.name || "" : "" });
    } catch (e) {
      setFit({ ok: false, reason: e?.message || "Couldn't search the league." });
    } finally {
      setFitBusy(false);
    }
  };

  const tradeFor = (r) => {
    if (!r?.team_id || !r?.id) return;
    setPendingTradeSeed?.({ partnerId: r.team_id, playerId: r.id });
    setScreen?.(SCREENS.TRADE);
  };

  if (error && !data) return <div className="sys-root"><p className="sys-empty">{error}</p></div>;
  if (!data) return <div className="sys-root"><p className="sys-empty">Drawing up the systems…</p></div>;

  const unit = units.find((u) => u.key === unitKey);
  const sw = data.impact?.since_switch?.[c?.key];
  const season = data.impact?.season;
  const yours = detail?.ok ? detail.yours : (c?.yours || []);
  const league = detail?.ok ? detail.league_best : (c?.league_best || []);

  return (
    <div className="sys-root">
      <div className="syh-top">
        <section className="sys-card">
          <h4>Team systems</h4>
          <nav className="syh-categories" aria-label="System categories">
            {cats.map((category, i) => (
              <button key={category.key} type="button" aria-pressed={i === catIdx} onClick={() => setCatIdx(i)}>
                <strong>{category.label}</strong>
                <small>{category.options.find((option) => option.key === category.selected)?.label || "Default"}</small>
              </button>
            ))}
          </nav>
        </section>

        {/* ------------------------------------------------ option carousel */}
        <section className="sys-card syh-optcard">
          <div className="syh-optcard__head">
            <h3>{c?.icon} {c?.label}</h3>
            <span className="syh-st">{c?.strength === "EV" ? "5v5" : c?.strength}</span>
          </div>
          <div className="syh-flow">
            <button type="button" className="syh-flow__nav" disabled={optIdx <= 0} onClick={() => setOptIdx((i) => Math.max(0, i - 1))} aria-label="Previous option">◀</button>
            <div className="syh-flow__track">
              {opts.map((o, i) => {
                const d = i - optIdx;
                const cls = d === 0 ? "is-focus" : Math.abs(d) === 1 ? "is-side" : "is-far";
                return (
                  <article
                    key={o.key}
                    className={`syh-opt ${cls}${o.key === c.selected ? " is-run" : ""}`}
                    role="button"
                    tabIndex={0}
                    aria-pressed={d === 0}
                    onClick={() => setOptIdx(i)}
                    onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); setOptIdx(i); } }}
                  >
                    {o.key === c.selected ? <em className="syh-opt__run">Running</em> : null}
                    <div className="syh-opt__top">
                      <strong>{o.label}</strong>
                      <span className="syh-opt__match">Match <i className={`sys-fit ${tone(o.match)}`}>{o.match}</i></span>
                    </div>
                    <p>{o.blurb}</p>
                    <div className="syh-opt__meta">
                      <span>Team fit <FitPill v={o.team_fit} grade={o.grade} /></span>
                      <span>Learned <LearnBar v={o.learned} max={data.learn_max} /></span>
                    </div>
                    <small className="syh-opt__clubs">{o.clubs_running ? `${o.clubs_running} club${o.clubs_running === 1 ? "" : "s"} run it` : "No club runs it"}</small>
                    {o.projection ? <Scoresheet p={o.projection} compact /> : null}
                    {d === 0 ? (
                      <>
                        <div className="syh-chips">{(o.chips || []).map((ch, k) => <Chip key={k} c={ch} />)}</div>
                        <small className="syh-reads">F read: {(o.skills_f || []).join(", ")} · D read: {(o.skills_d || []).join(", ")}</small>
                      </>
                    ) : null}
                  </article>
                );
              })}
            </div>
            <button type="button" className="syh-flow__nav" disabled={optIdx >= opts.length - 1} onClick={() => setOptIdx((i) => Math.min(opts.length - 1, i + 1))} aria-label="Next option">▶</button>
          </div>
          <div className="syh-dots">
            {opts.map((o, i) => <button key={o.key} type="button" className={i === optIdx ? "is-on" : ""} onClick={() => setOptIdx(i)} aria-label={o.label} />)}
          </div>
          <div className="syh-run">
            {focus && focus.key !== c?.selected ? (
              <button type="button" className="syh-runbtn" disabled={busy} onClick={runSystem}>{busy ? "Installing…" : `Run ${focus.label}`}</button>
            ) : <span className="syh-runlabel">This is your system. Players learn it every game they play.</span>}
            <p className="sys-note">{data.scale_note}</p>
          </div>
        </section>
      </div>

      {/* ------------------------------------------------ overall impact */}
      <section className="sys-card syh-profile">
        <h4>How your systems change your game</h4>
        <div className="syh-chips">
          {(data.profile_chips || []).length ? data.profile_chips.map((ch) => <Chip key={ch.stat} c={ch} />) : <span className="sys-empty">Right on the league norm.</span>}
        </div>
        {(data.profile_chips || []).length ? <details className="syh-exact">
          <summary>Exact numbers</summary>
          <div className="syh-chips">{data.profile_chips.map((ch) => <Chip key={ch.stat} c={ch} exact />)}</div>
        </details> : null}
      </section>

      <div className="syh-intel">
        <section className="sys-card syh-intel__impact">
          <h3>What {focus?.label} would do for you</h3>
          {detail?.projection ? <>
            <p className="syh-verdict">{verdict(detail.projection)} <small>(match {detail.projection.match})</small></p>
            <Scoresheet p={detail.projection} />
            <small className="syh-sub">{detail.projection.note}</small>
          </> : <p className="sys-empty">Working it out…</p>}
        </section>
        <section className="sys-card syh-intel__usage">
          <h3>Who runs it this season</h3>
          {detail?.usage ? <>
            <div className="syh-vs">
              <span><b>{detail.usage.summary.teams}</b>clubs</span>
              <span><b>{pct3(detail.usage.summary.pts_pct)}</b>pts% <i>vs {pct3(detail.usage.rest.pts_pct)} rest</i></span>
              <span><b>{detail.usage.summary.gf_pg ?? "—"}</b>GF/gm <i>vs {detail.usage.rest.gf_pg ?? "—"}</i></span>
              <span><b>{detail.usage.summary.ga_pg ?? "—"}</b>GA/gm <i>vs {detail.usage.rest.ga_pg ?? "—"}</i></span>
            </div>
            <ol className="sys-list syh-clubs">
              {detail.usage.clubs.map((cl) => (
                <li key={cl.team_id} className={cl.user ? "is-you" : ""}>
                  <span><strong>{cl.abbr || cl.name}{cl.user ? " (you)" : ""}</strong><small>{cl.gp} GP</small></span>
                  <em>{pct3(cl.pts_pct)} · {cl.gf_pg ?? "—"} GF · {cl.ga_pg ?? "—"} GA</em>
                </li>
              ))}
              {!detail.usage.clubs.length ? <li className="sys-empty">Nobody runs it right now. Be the first.</li> : null}
            </ol>
          </> : <p className="sys-empty">Checking the league…</p>}
        </section>
        <section className="sys-card syh-intel__history">
          <h3>League history</h3>
          {detail?.history && detail.history.seasons_tracked ? <>
            <div className="syh-vs">
              <span><b>{detail.history.teams}</b>team-seasons</span>
              <span><b>{pct3(detail.history.pts_pct)}</b>pts%</span>
              <span><b>{detail.history.playoff_trips}</b>playoff trips</span>
              <span><b>{detail.history.cups}</b>Cups <i>{detail.history.finals} Finals</i></span>
            </div>
            {detail.history.best ? <p className="syh-best">Best season with it: <strong>{detail.history.best.name}</strong> {detail.history.best.season} · {detail.history.best.record}{detail.history.best.champion ? " · won the Cup" : ""}</p> : null}
            <small className="syh-sub">Across {detail.history.seasons_tracked} archived season{detail.history.seasons_tracked === 1 ? "" : "s"} of this save.</small>
          </> : <p className="sys-empty">History starts when this season is archived. Every club's systems are recorded from then on, with records, playoff runs and Cups.</p>}
        </section>
      </div>

      <div className="sys-grid">
        <section className="sys-card">
          <h3>Your fits: {focus?.label}</h3>
          <ol className="sys-list syh-yours">
            {(yours || []).map((r) => (
              <li key={r.id} className={openRow === r.id ? "is-open" : ""} onClick={() => setOpenRow(openRow === r.id ? "" : r.id)}>
                <span><strong>{r.name}</strong><small>{r.pos} · {Math.round(Number(r.ovr) || 0)} OVR{r.learned ? ` · learned +${r.learned}` : ""}</small></span>
                <LearnBar v={r.learned} max={data.learn_max} />
                <FitPill v={r.fit} grade={r.grade} />
                {openRow === r.id && r.skills ? (
                  <div className="syh-skills">
                    {r.skills.map((s) => (
                      <div key={s.key} className={s.pull >= 0 ? "is-up" : "is-down"}>
                        <span>{s.label}</span><b>{s.rating}</b><i>{s.pull >= 0 ? "+" : ""}{s.pull}</i>
                      </div>
                    ))}
                    <small>{r.learned ? "Includes what he has already learned of it." : "He hasn't learned it yet."}</small>
                  </div>
                ) : null}
              </li>
            ))}
            {!detail ? <li className="sys-empty">Reading the roster…</li> : null}
          </ol>
        </section>

        <section className="sys-card">
          <h3>League's best fits</h3>
          <ol className="sys-list">
            {(league || []).map((r) => (
              <li key={r.id}>
                <span><strong>{r.name}</strong><small>{r.team_abbr} · {r.pos} · {Math.round(Number(r.ovr) || 0)} OVR{r.cap_m != null ? ` · $${r.cap_m.toFixed(2)}M` : ""}</small></span>
                <button type="button" className="sys-trade" onClick={() => tradeFor(r)}>Trade ›</button>
                <FitPill v={r.fit} grade={r.grade} />
              </li>
            ))}
          </ol>
        </section>

        <section className="sys-card syh-impact">
          <h3>Is it working?</h3>
          {sw ? (
            <>
              <h4>Since switching to {opts.find((o) => o.key === sw.option)?.label || sw.option}</h4>
              {sw.after ? (
                <table className="syh-table">
                  <thead><tr><th /><th>Before</th><th>After</th></tr></thead>
                  <tbody>
                    {STAT_ROWS.map(([k, lab]) => {
                      const b = sw.before?.[k];
                      const a = sw.after?.[k];
                      const better = a != null && b != null && a !== b ? (LOWER_BETTER.has(k) ? a < b : a > b) : null;
                      return (
                        <tr key={k}>
                          <td>{lab}</td><td>{b ?? "—"}</td>
                          <td className={better == null || k === "hits" ? "" : better ? "is-up" : "is-down"}>{a ?? "—"}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              ) : <p className="sys-empty">Play a game in it and the numbers show up here.</p>}
              <small className="syh-sub">Per game · {sw.after?.gp || 0} GP since the switch</small>
            </>
          ) : season ? (
            <>
              <h4>Season per game ({season.gp} GP)</h4>
              <table className="syh-table">
                <tbody>{STAT_ROWS.map(([k, lab]) => <tr key={k}><td>{lab}</td><td>{season[k] ?? "—"}</td></tr>)}</tbody>
              </table>
              <small className="syh-sub">Switch this system and we'll track before vs. after.</small>
            </>
          ) : <p className="sys-empty">No games yet. Before-and-after numbers appear once you switch and play.</p>}
        </section>
      </div>

      <section className="sys-card sys-linefit">
        <div className="sys-linefit__head">
          <h3>Line fit finder</h3>
          <p>Pick a unit, then fill its open spot or replace someone. Ranked mostly by how he'd click with the others, then system fit and overall.</p>
        </div>
        <label className="sys-linefit__pick">
          <span>Unit</span>
          <select value={unitKey} onChange={(e) => e.target.value && findFits(e.target.value)}>
            <option value="">Choose a line or pair…</option>
            {units.map((u) => <option key={u.key} value={u.key}>{u.label}</option>)}
          </select>
        </label>
        {unit ? (
          <div className="sys-linefit__replace">
            <span>Replace:</span>
            {unit.ids.map((id) => (
              <button key={id} type="button" onClick={() => findFits(unit.key, id)}>{playerMap?.[id]?.name || id}</button>
            ))}
            <button type="button" onClick={() => findFits(unit.key)}>Add a player</button>
          </div>
        ) : null}
        {fitBusy ? <p className="sys-empty">Checking chemistry across the league…</p> : null}
        {fit && fit.ok ? (
          <div className="sys-linefit__res">
            <div>
              <h4>Around the league{fit.replacing ? ` (replacing ${fit.replacing})` : ""}</h4>
              <ol className="sys-list">
                {(fit.league || []).map((r) => (
                  <li key={r.id}>
                    <span><strong>{r.name}</strong><small>{r.team_abbr} · {r.pos} · {Math.round(Number(r.ovr) || 0)} OVR{r.cap_m != null ? ` · $${r.cap_m.toFixed(2)}M` : ""}</small></span>
                    <em>Chemistry {r.chemistry} · system {r.grade}</em>
                    <button type="button" className="sys-trade" onClick={() => tradeFor(r)}>Trade ›</button>
                    <FitPill v={Math.round(r.score)} />
                  </li>
                ))}
              </ol>
            </div>
            <div>
              <h4>Already on your team</h4>
              <ol className="sys-list">
                {(fit.yours || []).map((r) => (
                  <li key={r.id}>
                    <span><strong>{r.name}</strong><small>{r.pos} · {Math.round(Number(r.ovr) || 0)} OVR</small></span>
                    <em>Chemistry {r.chemistry} · system {r.grade}</em>
                    <FitPill v={Math.round(r.score)} />
                  </li>
                ))}
                {!(fit.yours || []).length ? <li className="sys-empty">Nobody else in your lineup fits here.</li> : null}
              </ol>
            </div>
          </div>
        ) : fit && !fit.ok ? <p className="sys-empty">{fit.reason}</p> : null}
      </section>
      {error ? <p className="sys-empty">{error}</p> : null}
    </div>
  );
}
