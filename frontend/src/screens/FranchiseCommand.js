import DeskButton from "../components/desks/Desks";
import React from "react";
import { ago, where as savedWhere } from "../components/menu/MainMenu";
import { useGameUI } from "../game/GameUIContext";
import { SCREENS } from "../game/constants";
import { api, setFranchiseSessionId } from "../services/api";

/**
 * Franchise Command: the commissioner's office.
 * 50 sliders that reshape the save live (backend: services/franchise_command.py),
 * plus disk save / load and "start a new sim".
 */

const GROUP_ICON = { ice: "stick", growth: "bolt", chaos: "flame", money: "trophy", world: "pin" };
const MORE = [
  ["alerts", "Alerts", "mail"],
  ["save", "Save & load", "puck"],
  ["new", "New sim", "star"],
  ["log", "Change log", "clock"],
];

/** The setting in plain words: "Normal", "+30%", "20% of the cap". */
function fmtValue(s, v) {
  const n = Number(v);
  if (s.fmt === "toggle") return n >= 0.5 ? s.high || "On" : s.low || "Off";
  if (s.base != null) {
    const x = Number(s.base) + n;
    if (s.fmt === "pct") return `${Math.round(x * 100)}% of the cap`;
    if (s.fmt === "money") return `$${Math.max(0.5, x).toFixed(2)}M`;
    if (s.id === "retention_slots") return `${Math.round(x)} per club`;
    return `${Math.round(x)}%`;
  }
  if (s.channel === "abs") return `${n}${s.unit === " pts" ? (n === 1 ? " point" : " points") : s.unit}`;
  const d = Number(s.default);
  if (Math.abs(n - d) < 1e-9) return "Normal";
  if (s.fmt === "pct") return `${n > 0 ? "+" : ""}${Math.round(n * 100)}%`;
  if (s.unit === "%" && d === 100) return n <= 0 ? "Off" : `${n > d ? "+" : ""}${Math.round(n - d)}%`;
  const clean = Number.isInteger(n) ? String(n) : n.toFixed(1);
  if (s.unit === " pts") return `${n > 0 ? "+" : ""}${clean}% a year`;
  return `${n > 0 ? "+" : ""}${clean}${s.unit === "%" ? "%" : ""}`;
}

function isChanged(s, v) {
  return Math.abs(Number(v) - Number(s.default)) > 1e-9;
}

function SliderCard({ s, value, onChange }) {
  const changed = isChanged(s, value);
  const cls = `fcmd-card${changed ? " is-changed" : ""}`;
  if (s.fmt === "toggle") {
    const on = Number(value) >= 0.5;
    return (
      <div className={cls}>
        <h4>{s.label}</h4>
        <b className="fcmd-val">{fmtValue(s, value)}</b>
        <div className="fcmd-toggle" role="group" aria-label={s.label}>
          <button type="button" className={!on ? "is-on" : ""} aria-pressed={!on} onClick={() => onChange(s.id, 0)}>{s.low || "Off"}</button>
          <button type="button" className={on ? "is-on" : ""} aria-pressed={on} onClick={() => onChange(s.id, 1)}>{s.high || "On"}</button>
        </div>
        <p>{s.desc}</p>
      </div>
    );
  }
  const at = (v) => ((Number(v) - s.min) / (s.max - s.min || 1)) * 100;
  const pct = at(value);
  const def = at(s.default);
  return (
    <div className={cls}>
      <h4>{s.label}</h4>
      <b className="fcmd-val">{fmtValue(s, value)}</b>
      <div className="fcmd-track" style={{ "--lo": `${Math.min(pct, def)}%`, "--hi": `${Math.max(pct, def)}%`, "--def": `${def}%` }}>
        <input
          type="range"
          min={s.min}
          max={s.max}
          step={s.step}
          value={value}
          onChange={(e) => onChange(s.id, Number(e.target.value))}
          aria-label={s.label}
          aria-valuetext={fmtValue(s, value)}
        />
      </div>
      <div className="fcmd-ends">
        <span>{s.low || fmtValue(s, s.min)}</span>
        <span>{s.high || fmtValue(s, s.max)}</span>
      </div>
      <p>{s.desc}</p>
      {changed ? <button type="button" className="fcmd-undo" onClick={() => onChange(s.id, s.default)}>Back to normal</button> : null}
    </div>
  );
}

const LEVEL_LABEL = { popup: "Pop-up", ticker: "Ticker", off: "Off" };

/** Alert settings: everything at once, or each kind of alert on its own. */
function AlertsPanel({ flash }) {
  const [cfg, setCfg] = React.useState(null);
  const [busy, setBusy] = React.useState(false);
  React.useEffect(() => {
    let live = true;
    api.get("/api/franchise/notifications").then(({ data }) => live && setCfg(data)).catch(() => live && setCfg({ error: true }));
    return () => { live = false; };
  }, []);
  const save = async (body, msg) => {
    setBusy(true);
    try {
      const { data } = await api.post("/api/franchise/notifications", body);
      setCfg(data);
      if (msg) flash(msg);
    } finally {
      setBusy(false);
    }
  };
  if (!cfg) return <p className="fcmd-note">Loading alert settings…</p>;
  if (cfg.error) return <p className="fcmd-note">Couldn't load alert settings.</p>;
  const levels = cfg.levels || ["popup", "ticker", "off"];
  return (
    <div className="fcmd-alerts">
      <span className="fcmd-kicker">All alerts</span>
      <div className="fcmd-seg">
        {levels.map((l) => (
          <button key={l} type="button" disabled={busy} className={cfg.mode === l ? "is-on" : ""}
            onClick={() => save({ mode: l }, l === "off" ? "Alerts off" : l === "ticker" ? "Alerts go to the ticker" : "Pop-ups on")}>
            {LEVEL_LABEL[l]}
          </button>
        ))}
      </div>
      <p className="fcmd-note">
        Pop-up stops the sim. Ticker scrolls along the bottom. Off hides it.
        Trade offers to you always pop up, because they expire in a few days.
      </p>
      <span className="fcmd-kicker">Call-ups and send-downs</span>
      <div className="fcmd-seg">
        {[["ask", "Ask me"], ["auto", "Staff handle it"]].map(([k, label]) => (
          <button key={k} type="button" disabled={busy} className={(cfg.call_ups || "ask") === k ? "is-on" : ""}
            onClick={() => save({ call_ups: k }, k === "auto" ? "Staff handle depth moves" : "You pick who comes up")}>
            {label}
          </button>
        ))}
      </div>
      <p className="fcmd-note">
        Ask me: you pick who comes up when an injury leaves a hole. Staff handle it: they move depth players
        (under 80 overall, $1.5M or less) for you, waivers included. They never touch your lineup or your prospects.
      </p>
      <span className="fcmd-kicker">By kind</span>
      <div className="fcmd-alert-list">
        {(cfg.categories || []).map((c) => {
          const own = cfg.cats?.[c.key];
          const cur = own || cfg.mode;
          return (
            <div key={c.key} className="fcmd-alert-row">
              <div>
                <strong>{c.label}</strong>
                <small>{c.hint}{own ? "" : " (same as all alerts)"}</small>
              </div>
              <div className="fcmd-seg is-small">
                {levels.map((l) => (
                  <button key={l} type="button" disabled={busy} className={cur === l ? (own ? "is-on" : "is-inherit") : ""}
                    onClick={() => save({ cats: { [c.key]: own === l ? "inherit" : l } }, `${c.label}: ${own === l ? "follows All" : LEVEL_LABEL[l]}`)}>
                    {LEVEL_LABEL[l]}
                  </button>
                ))}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

export default function FranchiseCommand() {
  const { setScreen, refreshFranchise } = useGameUI();
  const [data, setData] = React.useState(null);
  const [vals, setVals] = React.useState({});
  const [group, setGroup] = React.useState("ice");
  const [err, setErr] = React.useState("");
  const [toast, setToast] = React.useState("");
  const [busy, setBusy] = React.useState(false);
  const [saveName, setSaveName] = React.useState("");
  const [carry, setCarry] = React.useState(true);
  const [confirmNew, setConfirmNew] = React.useState(false);
  const pending = React.useRef({});
  const timer = React.useRef(null);
  const toastTimer = React.useRef(null);

  const flash = React.useCallback((msg) => {
    setToast(msg);
    clearTimeout(toastTimer.current);
    toastTimer.current = setTimeout(() => setToast(""), 2200);
  }, []);

  const absorb = React.useCallback((d) => {
    if (!d || !d.sliders) return;
    setData(d);
    const v = {};
    d.sliders.forEach((s) => { v[s.id] = s.value; });
    setVals(v);
  }, []);

  React.useEffect(() => {
    let live = true;
    api.get("/api/franchise/command")
      .then(({ data: d }) => { if (live) absorb(d); })
      .catch((e) => { if (live) setErr(e?.response?.data?.detail || e.message || "Could not open Franchise Command."); });
    return () => { live = false; clearTimeout(timer.current); clearTimeout(toastTimer.current); };
  }, [absorb]);

  const post = React.useCallback(async (body, msg) => {
    setBusy(true);
    try {
      const { data: d } = await api.post("/api/franchise/command", body);
      absorb(d);
      if (msg) flash(msg);
      refreshFranchise?.();
    } catch (e) {
      setErr(e?.response?.data?.detail || e.message || "Change failed.");
      // The season started under us (423): show what is really set, and the lock.
      api.get("/api/franchise/command").then(({ data: d }) => absorb(d)).catch(() => {});
    } finally {
      setBusy(false);
    }
  }, [absorb, flash, refreshFranchise]);

  const onChange = React.useCallback((id, v) => {
    setVals((cur) => ({ ...cur, [id]: v }));
    pending.current[id] = v;
    clearTimeout(timer.current);
    timer.current = setTimeout(() => {
      const values = pending.current;
      pending.current = {};
      post({ values }, "Applied to your save");
    }, 280);
  }, [post]);

  const doSave = async () => {
    setBusy(true);
    try {
      const { data: d } = await api.post("/api/franchise/save", { name: saveName });
      setData((cur) => (cur ? { ...cur, saves: d.saves || cur.saves } : cur));
      flash(`Saved “${d?.save?.name || "franchise"}”`);
      setSaveName("");
    } catch (e) {
      setErr(e?.response?.data?.detail || e.message || "Save failed.");
    } finally {
      setBusy(false);
    }
  };

  const doLoad = async (slot) => {
    setBusy(true);
    try {
      const { data: d } = await api.post("/api/franchise/load", { slot });
      if (d?.session_id) {
        setFranchiseSessionId(d.session_id);
        window.location.reload();
      }
    } catch (e) {
      setErr(e?.response?.data?.detail || e.message || "Load failed.");
      setBusy(false);
    }
  };

  const doNewSim = async () => {
    setBusy(true);
    try {
      await api.post("/api/franchise/new-sim", { carry_sliders: carry });
      setScreen(SCREENS.SETUP);
    } catch (e) {
      setErr(e?.response?.data?.detail || e.message || "Could not start a new sim.");
      setBusy(false);
    }
  };

  const sliders = data?.sliders || [];
  const groups = data?.groups || [];
  const env = data?.environment;
  const rules = data?.rules || {};
  const activeGroup = groups.find((g) => g.id === group);
  const more = MORE.find(([id]) => id === group);
  const shown = sliders.filter((s) => s.group === group);
  const changedBy = (gid) => sliders.filter((s) => s.group === gid && isChanged(s, vals[s.id])).length;
  const changedAll = sliders.filter((s) => isChanged(s, vals[s.id])).length;
  const lock = data?.lock || { locked: false };
  const goals = Number(env?.scoring_env || 1);
  const pctGoals = Math.round((goals - 1) * 100);

  return (
    <div className="fcmd">
      <aside className="fcmd-rail">
        <button type="button" className="fcmd-rail__home" onClick={() => setScreen(SCREENS.HUB)}>◀ Hub</button>
        <nav aria-label="Franchise Command">
          {groups.map((g) => (
            <button key={g.id} type="button" className={`fcmd-rail__btn${group === g.id ? " is-on" : ""}`} aria-current={group === g.id ? "page" : undefined} onClick={() => setGroup(g.id)}>
              <i style={{ "--ic": `var(--pxi-${GROUP_ICON[g.id] || "puck"})` }} aria-hidden="true" />
              <span>{g.label}</span>
              {changedBy(g.id) ? <b title="Settings changed here">{changedBy(g.id)}</b> : null}
            </button>
          ))}
          <hr />
          {MORE.map(([id, label, icon]) => (
            <button key={id} type="button" className={`fcmd-rail__btn is-more${group === id ? " is-on" : ""}`} aria-current={group === id ? "page" : undefined} onClick={() => setGroup(id)}>
              <i style={{ "--ic": `var(--pxi-${icon})` }} aria-hidden="true" />
              <span>{label}</span>
            </button>
          ))}
        </nav>
      </aside>

      <main className="fcmd-main">
        <header className="fcmd-top">
          <div className="fcmd-title">
            <h1>Franchise Command</h1>
            <span>{[data?.team, data?.season].filter(Boolean).join(" · ")}</span>
          </div>
          <div className={`fcmd-lockline${lock.locked ? " is-locked" : ""}`} role="status">
            <strong>{lock.locked ? lock.title : `${changedAll} of ${sliders.length || 50} settings changed`}</strong>
            <span>{lock.locked ? lock.note : "Locks at the first regular season game"}</span>
          </div>
          <div className="fcmd-acts">
            <DeskButton name="stops">Stop the sim when</DeskButton>
            <button type="button" className="fcmd-btn" disabled={busy || lock.locked} onClick={() => post({ randomize: true }, "Random league set")}>Surprise me</button>
            <button type="button" className="fcmd-btn is-plain" disabled={busy || lock.locked || !changedAll} onClick={() => post({ reset: true }, "Everything back to normal")}>Reset all</button>
          </div>
        </header>

        {err ? <button type="button" className="fcmd-error" onClick={() => setErr("")}>{err} <u>Dismiss</u></button> : null}
        {!data && !err ? <div className="fcmd-loading">Opening the commissioner's office…</div> : null}

        {data && !more ? (
          <>
            <section className="fcmd-now" aria-label="What your league plays like">
              <div className="is-lead">
                <em>Goals per game</em>
                <b>{pctGoals ? `${pctGoals > 0 ? "+" : ""}${pctGoals}%` : "Normal"}</b>
              </div>
              <div>
                <em>A 70-point year is rated like</em>
                <b>{Math.round(env?.example?.forward_equivalent ?? 70)} points{Math.round(env?.example?.defense_equivalent ?? 70) !== Math.round(env?.example?.forward_equivalent ?? 70) ? <small> ({Math.round(env.example.defense_equivalent)} for D)</small> : null}</b>
              </div>
              <div><em>Win · OT win · OT loss</em><b>{rules.pts_reg_win ?? 2} · {rules.pts_ot_win ?? 2} · {rules.pts_otl ?? 1}</b></div>
              <div><em>Overtime</em><b>{Math.round(rules.ot_minutes ?? 5)} min</b></div>
              <div><em>Tie games</em><b>{rules.ties_allowed ? "Yes" : "No"}</b></div>
            </section>

            <div className={`fcmd-stage${lock.locked ? " is-locked" : ""}`}>
              <div className="fcmd-stage__in" inert={lock.locked || undefined}>
                <div className="fcmd-head">
                  <h2>{activeGroup?.label}</h2>
                  <p>{activeGroup?.blurb}</p>
                </div>
                <div className={`fcmd-grid n-${shown.length}`}>
                  {shown.map((s) => (
                    <SliderCard key={s.id} s={s} value={vals[s.id] ?? s.default} onChange={onChange} />
                  ))}
                </div>
                <div className="fcmd-presets">
                  <h3>Quick setups</h3>
                  {(data.presets || []).map((p) => (
                    <button key={p.id} type="button" disabled={busy} title={p.blurb} className={data.preset === p.label || (p.id === "standard" && data.preset === "standard") ? "is-on" : ""} onClick={() => post({ preset: p.id }, `${p.label} loaded`)}>
                      <strong>{p.label}</strong>
                      <small>{p.blurb}</small>
                    </button>
                  ))}
                </div>
              </div>
              {lock.locked ? (
                <div className="fcmd-lock">
                  <i aria-hidden="true" />
                  <strong>{lock.title}</strong>
                  <p>League settings can't change while games count.</p>
                  <p>{lock.note}</p>
                </div>
              ) : null}
            </div>
          </>
        ) : null}

        {data && more ? (
          <section className={`fcmd-page is-${group}`}>
            <div className="fcmd-head"><h2>{more[1]}</h2></div>
            <div className="fcmd-sheet">
              {group === "alerts" ? <AlertsPanel flash={flash} /> : null}
              {group === "save" ? (
        <div className="fcmd-saves">
          <label className="fcmd-field">
            <span>Save name</span>
            <input value={saveName} maxLength={60} placeholder={`${data.team || "Franchise"} ${data.season || ""}`.trim()} onChange={(e) => setSaveName(e.target.value)} />
          </label>
          <button type="button" className="fcmd-btn is-go" disabled={busy} onClick={doSave}>Save franchise</button>
          <p className="fcmd-note">Using the same name replaces the old save. Earlier copies, renaming and deleting are under Load franchise on the main menu.</p>
          <div className="fcmd-savelist">
            {(data.saves || []).length === 0 ? <p className="fcmd-note">No saves yet.</p> : null}
            {(data.saves || []).map((sv) => (
              <div key={sv.slot} className="fcmd-save">
                <div>
                  <strong>{sv.kind === "auto" ? `Autosave, ${sv.team || "franchise"}` : sv.name}</strong>
                  <small>{[sv.kind === "auto" ? "" : sv.team, savedWhere(sv), sv.record].filter(Boolean).join(", ")}. Saved {ago(sv.stamp)}</small>
                </div>
                <button type="button" className="fcmd-btn is-small" disabled={busy} onClick={() => doLoad(sv.slot)}>Load</button>
              </div>
            ))}
          </div>
        </div>
              ) : null}
              {group === "new" ? (
        <div className="fcmd-new">
          <p>Start a brand-new franchise from team select. Save this one first if you want to come back to it.</p>
          <label className="fcmd-check">
            <input type="checkbox" checked={carry} onChange={(e) => setCarry(e.target.checked)} />
            <span>Carry these {changedAll} slider changes into the new sim</span>
          </label>
          {!confirmNew ? (
            <button type="button" className="fcmd-btn is-warn" disabled={busy} onClick={() => setConfirmNew(true)}>Start a new sim</button>
          ) : (
            <div className="fcmd-confirm">
              <strong>Leave this franchise?</strong>
              <div>
                <button type="button" className="fcmd-btn is-warn" disabled={busy} onClick={doNewSim}>Yes, new sim</button>
                <button type="button" className="fcmd-btn is-ghost" onClick={() => setConfirmNew(false)}>Not yet</button>
              </div>
            </div>
          )}
        </div>
              ) : null}
              {group === "log" ? (
        <ol className="fcmd-log">
          {(data.history || []).length === 0 ? <li className="is-empty">No changes yet.</li> : null}
          {(data.history || []).map((h, i) => (
            <li key={i}>
              <small>{h.date || h.season || ""}</small>
              <span>{h.what}</span>
            </li>
          ))}
        </ol>
              ) : null}
            </div>
          </section>
        ) : null}
      </main>
      {toast ? <div className="fcmd-toast" role="status">{toast}</div> : null}
    </div>
  );
}
