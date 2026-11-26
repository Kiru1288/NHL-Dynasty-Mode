import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { getFranchiseSystems, getSystemOption, getSystemsLineFit, setFranchiseSystem } from "../../../services/franchiseService";
import { useGameUI } from "../../../game/GameUIContext";
import { SCREENS } from "../../../game/constants";

/**
 * Strategy board → Systems hub. A spinning wheel of 12 categories (forecheck, neutral
 * zone, D-zone, breakout, entries, O-zone, D activation, shots, physical, tempo, PP, PK),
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

function Chip({ c }) {
  const sign = c.pct > 0 ? "+" : "";
  return <span className={`syh-chip is-${c.tone}`}>{sign}{c.pct}% {c.label}</span>;
}

function LearnBar({ v, max }) {
  const pct = Math.max(0, Math.min(100, ((v || 0) / (max || 8)) * 100));
  return (
    <span className="syh-learn" title={`Learned +${(v || 0).toFixed(1)} of +${max || 8}`}>
      <i style={{ width: `${pct}%` }} />
    </span>
  );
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
  const [turns, setTurns] = useState(0); // unwrapped wheel position, so it spins the short way
  const [optIdx, setOptIdx] = useState(0);
  const [detail, setDetail] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [openRow, setOpenRow] = useState("");
  const [unitKey, setUnitKey] = useState("");
  const [fit, setFit] = useState(null);
  const [fitBusy, setFitBusy] = useState(false);
  const wheelRef = useRef(null);
  const wheelLock = useRef(0);

  useEffect(() => {
    let live = true;
    getFranchiseSystems()
      .then((d) => live && setData(d))
      .catch((e) => live && setError(e?.message || "Couldn't load systems."));
    return () => { live = false; };
  }, []);

  const cats = data?.categories || [];
  const n = cats.length || 12;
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

  const spinTo = useCallback((i) => {
    const target = ((i % n) + n) % n;
    setTurns((t) => {
      const cur = ((t % n) + n) % n;
      let d = target - cur;
      if (d > n / 2) d -= n;
      if (d < -n / 2) d += n;
      return t + d;
    });
    setCatIdx(target);
  }, [n]);

  const spin = useCallback((step) => spinTo(catIdx + step), [catIdx, spinTo]);

  useEffect(() => {
    const el = wheelRef.current;
    if (!el) return undefined;
    const onWheel = (e) => {
      e.preventDefault();
      const now = Date.now();
      if (now - wheelLock.current < 180) return;
      wheelLock.current = now;
      spin(e.deltaY > 0 ? 1 : -1);
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, [spin]);

  const onKey = (e) => {
    if (e.key === "ArrowRight" || e.key === "ArrowDown") { e.preventDefault(); spin(1); }
    if (e.key === "ArrowLeft" || e.key === "ArrowUp") { e.preventDefault(); spin(-1); }
  };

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

  const step = 360 / n;
  const selected = opts.find((o) => o.key === c?.selected);
  const unit = units.find((u) => u.key === unitKey);
  const sw = data.impact?.since_switch?.[c?.key];
  const season = data.impact?.season;
  const yours = detail?.ok ? detail.yours : (c?.yours || []);
  const league = detail?.ok ? detail.league_best : (c?.league_best || []);

  return (
    <div className="sys-root">
      <div className="syh-top">
        {/* ------------------------------------------------ the wheel */}
        <section className="sys-card syh-wheelcard">
          <h4>Systems hub</h4>
          <div className="syh-wheel" ref={wheelRef} tabIndex={0} onKeyDown={onKey} aria-label="Spin to choose a category">
            <span className="syh-pointer" aria-hidden="true">▼</span>
            <div className="syh-ring" style={{ transform: `rotate(${-turns * step}deg)` }}>
              {cats.map((x, i) => {
                const o = x.options.find((y) => y.key === x.selected);
                return (
                  <button
                    key={x.key}
                    type="button"
                    className={`syh-tok ${tone(o?.match)}${i === catIdx ? " is-on" : ""}`}
                    style={{ transform: `rotate(${i * step}deg) translateY(-118px) rotate(${-i * step + turns * step}deg)` }}
                    onClick={() => spinTo(i)}
                    title={`${x.label}: ${o?.label || ""}`}
                  >
                    <span>{x.icon}</span>
                  </button>
                );
              })}
            </div>
            <div className="syh-hub">
              <span className="syh-hub__icon">{c?.icon}</span>
              <small>{c?.label}</small>
              <b>{selected?.label}</b>
              <i className={`sys-fit ${tone(selected?.match)}`}>{selected?.match ?? "—"}</i>
            </div>
          </div>
          <div className="syh-spin">
            <button type="button" onClick={() => spin(-1)} aria-label="Previous category">◀</button>
            <span>{catIdx + 1} / {n}</span>
            <button type="button" onClick={() => spin(1)} aria-label="Next category">▶</button>
          </div>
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
                    style={{ transform: `translateX(${d * 58}%) scale(${d === 0 ? 1 : 0.82}) rotateY(${d * -18}deg)`, zIndex: 10 - Math.abs(d) }}
                    onClick={() => setOptIdx(i)}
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
        <h4>What your 12 systems do to your numbers (vs. a league-average club)</h4>
        <div className="syh-chips">
          {(data.profile_chips || []).length ? data.profile_chips.map((ch) => <Chip key={ch.stat} c={ch} />) : <span className="sys-empty">Right on the league norm.</span>}
        </div>
      </section>

      <div className="sys-grid">
        <section className="sys-card">
          <h3>Your fits: {focus?.label}</h3>
          <ol className="sys-list syh-yours">
            {(yours || []).map((r) => (
              <li key={r.id} className={openRow === r.id ? "is-open" : ""} onClick={() => setOpenRow(openRow === r.id ? "" : r.id)}>
                <span><strong>{r.name}</strong><small>{r.pos} · {r.ovr} OVR{r.learned ? ` · learned +${r.learned}` : ""}</small></span>
                <LearnBar v={r.learned} max={data.learn_max} />
                <FitPill v={r.fit} grade={r.grade} />
                {openRow === r.id && r.skills ? (
                  <div className="syh-skills">
                    {r.skills.map((s) => (
                      <div key={s.key} className={s.pull >= 0 ? "is-up" : "is-down"}>
                        <span>{s.label}</span><b>{s.rating}</b><i>{s.pull >= 0 ? "+" : ""}{s.pull}</i>
                      </div>
                    ))}
                    <small>Base {r.base} + learned {r.learned} = {r.fit}</small>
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
                <span><strong>{r.name}</strong><small>{r.team_abbr} · {r.pos} · {r.ovr} OVR{r.cap_m != null ? ` · $${r.cap_m.toFixed(2)}M` : ""}</small></span>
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
          <p>Pick a unit, then fill its open spot or replace someone. Ranked by chemistry with the others (55%), fit with your systems (25%) and overall (20%).</p>
        </div>
        <div className="sys-linefit__units">
          {units.map((u) => (
            <button key={u.key} type="button" className={u.key === unitKey ? "is-on" : ""} onClick={() => findFits(u.key)}>{u.label}</button>
          ))}
        </div>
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
                    <span><strong>{r.name}</strong><small>{r.team_abbr} · {r.pos} · {r.ovr} OVR{r.cap_m != null ? ` · $${r.cap_m.toFixed(2)}M` : ""}</small></span>
                    <em>Chem {r.chemistry} · Sys {r.grade}</em>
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
                    <span><strong>{r.name}</strong><small>{r.pos} · {r.ovr} OVR</small></span>
                    <em>Chem {r.chemistry} · Sys {r.grade}</em>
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
