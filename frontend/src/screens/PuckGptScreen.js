import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useFranchiseState, useGameUI } from "../game/GameUIContext";
import { SCREENS } from "../game/constants";
import {
  getPuckGptLlmStatus,
  getPuckGptModelDownload,
  setPuckGptLlm,
  startPuckGptModelDownload,
  streamPuckGpt,
  warmPuckGpt,
} from "../services/franchiseService";
import { PlayerProfileModal, normalizeRosterBrowserPlayer } from "./RosterScreen";
import { Pucky } from "../components/game/PuckBuddy";

/**
 * PuckGPT: Pucky's broadcast booth.
 * Every question gets the save's instant read first (the classic engine, milliseconds),
 * then Pucky's take streams in word by word from the local AI (Ollama).
 * Backend: /api/franchise/puckgpt/stream (services/puckgpt/engine.stream_ask + llm.stream).
 */

const RUNDOWN = [
  { key: "team", icon: "🏒", label: "My team", qs: ["How is my team doing?", "Why are we losing?", "Who carried us?", "What does my team need?"] },
  { key: "players", icon: "⭐", label: "Players", qs: ["Who's my best D?", "Who's slumping on my team?", "Compare my top two centres", "Who's my most underrated player?"] },
  { key: "lines", icon: "🧩", label: "Lines & fits", qs: ["Who fits my 2nd pair?", "Which goalie should start?", "Best line combos on my team", "Who should play PP1?"] },
  { key: "trades", icon: "🔁", label: "Trades & cap", qs: ["Best trade targets", "Worst contract on my team", "Who should I sell?", "How much cap space do I have?"] },
  { key: "prospects", icon: "🌱", label: "Prospects", qs: ["Top prospects", "Best prospects in my system", "Who's ready for the NHL?", "Top draft prospects this year"] },
  { key: "league", icon: "🏆", label: "League", qs: ["Standings", "Most goals this season", "Points leaders", "Who are the Cup favourites?"] },
];

const PLACEHOLDERS = [
  "whos my bets dman",
  "why are we losing",
  "compare mcdavid and matthews",
  "best cheap D under 3M",
  "should i trade my backup goalie",
  "who carried us last month",
];

function findPlayerInState(state, pid) {
  const want = String(pid || "");
  if (!want || !state) return null;
  const seen = new Set();
  const queue = [[state, 0]];
  while (queue.length) {
    const [node, depth] = queue.shift();
    if (!node || typeof node !== "object" || seen.has(node)) continue;
    seen.add(node);
    if (!Array.isArray(node) && String(node.player_id ?? node.id ?? "") === want && (node.name || node.full_name)) return node;
    if (depth >= 5) continue;
    const kids = Array.isArray(node) ? node : Object.values(node);
    for (const k of kids) if (k && typeof k === "object") queue.push([k, depth + 1]);
  }
  return null;
}

function cellText(cell) {
  if (cell === null || cell === undefined || cell === "") return "—";
  if (typeof cell === "object") return String(cell.label ?? cell.text ?? cell.value ?? "—");
  return String(cell);
}

function cellId(cell) {
  return cell && typeof cell === "object" ? cell.player_id || cell.id || null : null;
}

function secs(ms) {
  return ms == null ? "" : `${(ms / 1000).toFixed(ms < 10000 ? 1 : 0)}s`;
}

/** Plain text with "• " / "- " bullets and stray markdown cleaned up. */
function RichText({ text, live }) {
  const clean = String(text || "").replace(/\*\*|__/g, "").replace(/^#+\s*/gm, "");
  const lines = clean.split(/\n+/).map((l) => l.trim()).filter(Boolean);
  const blocks = [];
  let list = null;
  lines.forEach((l, i) => {
    const m = l.match(/^(?:[•\-*]|\d+[.)])\s+(.*)$/);
    if (m) {
      if (!list) {
        list = [];
        blocks.push({ list });
      }
      list.push(m[1]);
    } else {
      list = null;
      blocks.push({ p: l, i });
    }
  });
  return (
    <div className="pg2-rich">
      {blocks.map((b, i) => (b.list ? (
        <ul key={i}>{b.list.map((x, j) => <li key={j}>{x}</li>)}</ul>
      ) : <p key={i}>{b.p}</p>))}
      {live ? <span className="pg2-caret" aria-hidden="true" /> : null}
    </div>
  );
}

function ResultTable({ table, onOpenPlayer }) {
  if (!table || !Array.isArray(table.rows) || !table.rows.length) return null;
  const ids = Array.isArray(table.ids) ? table.ids : [];
  return (
    <div className="pg2-table-wrap">
      <table className="pg2-table">
        <thead>
          <tr>{(table.cols || []).map((c, ci) => <th key={`${c}-${ci}`}>{c}</th>)}</tr>
        </thead>
        <tbody>
          {table.rows.map((row, i) => {
            const pid = ids[i] || cellId(row[0]);
            return (
              <tr key={`${pid || "r"}-${i}`} className={pid ? "is-link" : ""} onClick={pid ? () => onOpenPlayer(pid, cellText(row[0])) : undefined}>
                {row.map((cell, j) => <td key={j}>{cellText(cell)}</td>)}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function Clarify({ items, onAsk }) {
  if (!Array.isArray(items) || !items.length) return null;
  return (
    <div className="pg2-chips">
      {items.map((c) => (
        <button key={c.query} type="button" className="pg2-chip is-clarify" onClick={() => onAsk(c.query)}>
          {c.label}<small>{c.query}</small>
        </button>
      ))}
    </div>
  );
}

function Cards({ items, onOpenPlayer }) {
  if (!Array.isArray(items) || !items.length) return null;
  return (
    <div className="pg2-cards">
      {items.map((c) => (
        <button key={c.id} type="button" className="pg2-card" onClick={() => onOpenPlayer(c.id, c.label)}>
          <b>{c.label}</b><span>{c.sub}</span>
        </button>
      ))}
    </div>
  );
}

/** The classic engine's answer: the stat crew's instant read. */
function InstantRead({ res, onAsk, onOpenPlayer, compact }) {
  if (!res) return null;
  return (
    <div className={`pg2-instant${compact ? " is-compact" : ""}`}>
      {!compact ? (res.say ? <RichText text={res.say} /> : res.answer ? <h3 className="pg2-headline">{res.answer}</h3> : null) : null}
      {Array.isArray(res.sections) ? res.sections.map((sec, si) => (
        <section key={si} className="pg2-section">
          <h4>{sec.q}</h4>
          {sec.say ? <RichText text={sec.say} /> : null}
          {Array.isArray(sec.analysis) && sec.analysis.length ? <ul className="pg2-notes">{sec.analysis.map((l, i) => <li key={i}>{l}</li>)}</ul> : null}
          <Clarify items={sec.clarify} onAsk={onAsk} />
          <Cards items={sec.cards} onOpenPlayer={onOpenPlayer} />
          <ResultTable table={sec.table} onOpenPlayer={onOpenPlayer} />
        </section>
      )) : null}
      {!compact && Array.isArray(res.analysis) && res.analysis.length ? <ul className="pg2-notes">{res.analysis.map((l, i) => <li key={i}>{l}</li>)}</ul> : null}
      <Clarify items={res.clarify} onAsk={onAsk} />
      <Cards items={res.cards} onOpenPlayer={onOpenPlayer} />
      <ResultTable table={res.table} onOpenPlayer={onOpenPlayer} />
    </div>
  );
}

function LiveClock({ since, running }) {
  const [now, setNow] = useState(Date.now());
  useEffect(() => {
    if (!running) return undefined;
    const t = setInterval(() => setNow(Date.now()), 100);
    return () => clearInterval(t);
  }, [running]);
  return <b className="pg2-clock">{((now - since) / 1000).toFixed(1)}s</b>;
}

function Turn({ turn, onAsk, onOpenPlayer, model }) {
  const { instant, confident, take, lookups, final, stage, error, started } = turn;
  const live = stage === "streaming" || stage === "routing" || stage === "reading";
  const classicOnly = final && final.classic_only;
  const fallback = classicOnly ? (final.result || instant) : null;
  const aiRes = final && !classicOnly ? final.result : null;
  const showInstant = instant && (confident || classicOnly);
  const aiTable = aiRes?.table && !(showInstant && instant?.table) ? aiRes.table : null;
  const followups = (aiRes?.followups?.length ? aiRes.followups : (fallback || instant)?.followups) || [];
  const nextUp = [...new Set(followups)].slice(0, 4);

  return (
    <article className={`pg2-turn is-${stage}`}>
      <div className="pg2-caller">
        <span className="pg2-caller__tag">📞 Line 1 · GM</span>
        <p>{turn.query}</p>
      </div>

      {lookups.length ? (
        <div className="pg2-ticker" aria-label="What Pucky checked">
          <span className="pg2-ticker__lbl">Checked</span>
          {lookups.map((l, i) => <span key={i} className="pg2-ticker__item">✓ {l}</span>)}
        </div>
      ) : null}

      {error ? <p className="pg2-error" role="alert">{error}</p> : null}

      {showInstant ? (
        <section className="pg2-block pg2-block--instant">
          <header>
            <span className="pg2-lamp is-green" /> Instant read
            <small>{instant.elapsed_ms != null ? `${Math.round(instant.elapsed_ms)} ms` : ""}</small>
          </header>
          <InstantRead res={instant} onAsk={onAsk} onOpenPlayer={onOpenPlayer} compact={Boolean(take) && !classicOnly} />
        </section>
      ) : null}

      {classicOnly && !showInstant && fallback ? (
        <section className="pg2-block pg2-block--instant">
          <header><span className="pg2-lamp is-green" /> Stat crew</header>
          <InstantRead res={fallback} onAsk={onAsk} onOpenPlayer={onOpenPlayer} />
        </section>
      ) : null}

      {!classicOnly && (take || live) ? (
        <section className="pg2-block pg2-block--take">
          <div className="pg2-take__avatar"><Pucky size="md" talking={stage === "streaming"} bobbing={live} /></div>
          <div className="pg2-take__bubble">
            <header>
              Pucky's take
              <small>
                {model}
                {aiRes?.first_token_ms != null ? ` · first word ${secs(aiRes.first_token_ms)}` : ""}
                {aiRes?.elapsed_ms != null ? ` · ${secs(aiRes.elapsed_ms)}` : ""}
              </small>
            </header>
            {take ? <RichText text={take} live={stage === "streaming"} /> : (
              <p className="pg2-wait">
                {stage === "reading" ? "Pulling the tape…" : lookups.length ? "Crunching the numbers…" : "Reading your question…"}
                <LiveClock since={started} running={live} />
              </p>
            )}
            <ResultTable table={aiTable} onOpenPlayer={onOpenPlayer} />
          </div>
        </section>
      ) : null}

      {!live && followups.length ? (
        <div className="pg2-chips pg2-follow">
          <span>Next up:</span>
          {nextUp.map((f) => <button key={f} type="button" className="pg2-chip" onClick={() => onAsk(f)}>{f}</button>)}
        </div>
      ) : null}
    </article>
  );
}

function ModelSwitch({ llm, onStatus }) {
  const [busy, setBusy] = useState("");
  const choices = llm?.choices || [];
  const installed = new Set((llm?.installed || []).map(String));
  if (!choices.length || !llm?.ollama) return null;
  const pick = async (m) => {
    if (m === llm.model) return;
    setBusy(m);
    try {
      let st = await setPuckGptLlm({ model: m, enabled: true });
      if (!st.ready) {
        await startPuckGptModelDownload();
        st = await getPuckGptLlmStatus();
      } else {
        warmPuckGpt().catch(() => {});
      }
      onStatus(st);
    } catch {
      // The server was too busy to answer: show what is really set instead of failing silently.
      await getPuckGptLlmStatus().then(onStatus).catch(() => {});
    } finally {
      setBusy("");
    }
  };
  return (
    <div className="pg2-models" role="radiogroup" aria-label="AI model">
      {choices.map((c) => {
        const on = c.model === llm.model;
        const have = installed.has(c.model) || installed.has(`${c.model}:latest`);
        return (
          <button key={c.model} type="button" role="radio" aria-checked={on} className={on ? "is-on" : ""} disabled={Boolean(busy)} onClick={() => pick(c.model)} title={`${c.blurb} (${c.size_gb} GB)`}>
            <b>{c.label === "Turbo" ? "⚡" : "🧠"} {c.label}</b>
            <small>{busy === c.model ? "…" : have ? c.model.split(":")[1] : `get ${c.size_gb}GB`}</small>
          </button>
        );
      })}
    </div>
  );
}

function AiSetup({ llm, onStatus }) {
  const [pull, setPull] = useState(llm?.pull || null);
  const [checking, setChecking] = useState(false);
  const pulling = pull && pull.state === "pulling";

  useEffect(() => {
    if (!pulling) return undefined;
    const t = setInterval(async () => {
      try {
        const p = await getPuckGptModelDownload();
        setPull(p);
        if (p.state !== "pulling") onStatus(await getPuckGptLlmStatus());
      } catch {
        /* keep polling */
      }
    }, 1000);
    return () => clearInterval(t);
  }, [pulling, onStatus]);

  const recheck = async () => {
    setChecking(true);
    try { onStatus(await getPuckGptLlmStatus()); } finally { setChecking(false); }
  };
  const download = async () => {
    try { setPull(await startPuckGptModelDownload()); } catch (err) { setPull({ state: "error", error: err?.message || "Couldn't start the download." }); }
  };
  const pct = pull && typeof pull.percent === "number" ? pull.percent : null;
  const gb = (n) => (Number(n || 0) / 1e9).toFixed(2);
  const choice = (llm.choices || []).find((c) => c.model === llm.model);

  return (
    <section className="pg2-setup">
      <div>
        <span className="pg2-setup__kick">Booth setup</span>
        <h3>{llm.ollama ? `Download ${choice?.label || "the AI"} (${choice?.size_gb || "?"} GB)` : "Step 1: get Ollama (free)"}</h3>
        <p>{llm.ollama ? "One time. Answers are written on this PC from your save's real numbers. Turbo is the quick one." : "The AI runs on the machine that runs the game's server. Install Ollama, open it, then check again."}</p>
      </div>
      <div className="pg2-setup__act">
        {!llm.ollama ? (
          <>
            <a className="pg2-btn" href="https://ollama.com/download" target="_blank" rel="noreferrer">Get Ollama</a>
            <button type="button" className="pg2-btn is-ghost" disabled={checking} onClick={recheck}>{checking ? "Checking…" : "Check again"}</button>
          </>
        ) : pulling ? (
          <div className="pg2-progress">
            <i><s style={{ width: `${pct ?? 3}%` }} /></i>
            <small>{pct != null ? `${pct}% · ${gb(pull.completed)} of ${gb(pull.total)} GB` : pull.status || "Starting…"}</small>
          </div>
        ) : (
          <button type="button" className="pg2-btn" onClick={download}>{pull && pull.state === "error" ? "Retry download" : "Download"}</button>
        )}
        {pull && pull.state === "error" ? <small className="pg2-setup__err">{pull.error}</small> : null}
      </div>
    </section>
  );
}

export default function PuckGptScreen() {
  const { setScreen } = useGameUI();
  const franchiseState = useFranchiseState();
  const [query, setQuery] = useState("");
  const [turns, setTurns] = useState([]);
  const [topic, setTopic] = useState("team");
  const [dossier, setDossier] = useState(null);
  const [dossierTab, setDossierTab] = useState("overview");
  const [llm, setLlm] = useState(null);
  const [ph, setPh] = useState(0);
  const endRef = useRef(null);
  const inputRef = useRef(null);
  const abortRef = useRef(null);

  const busy = turns.some((t) => t.stage !== "done");

  useEffect(() => {
    let live = true;
    getPuckGptLlmStatus()
      .then((st) => {
        if (!live) return;
        setLlm(st);
        if (st.ready) warmPuckGpt().catch(() => {}); // load the model while you type
      })
      .catch(() => live && setLlm({ ready: false, enabled: false, reason: "Couldn't reach the backend." }));
    return () => { live = false; abortRef.current?.(); };
  }, []);

  useEffect(() => {
    const t = setInterval(() => setPh((i) => (i + 1) % PLACEHOLDERS.length), 3500);
    return () => clearInterval(t);
  }, []);

  useEffect(() => {
    if (!turns.length) return;
    endRef.current?.scrollIntoView?.({ behavior: "smooth", block: "end" });
  }, [turns]);

  useEffect(() => { inputRef.current?.focus?.(); }, []);

  const patch = useCallback((id, fn) => setTurns((prev) => prev.map((t) => (t.id === id ? { ...t, ...fn(t) } : t))), []);

  const ask = (text) => {
    const q = String(text ?? query).trim();
    if (!q || busy) return;
    setQuery("");
    const id = `${Date.now()}-${Math.random()}`;
    setTurns((prev) => [...prev, { id, query: q, stage: "reading", instant: null, confident: false, take: "", lookups: [], final: null, error: "", started: Date.now() }]);
    abortRef.current = streamPuckGpt(q, (ev) => {
      if (ev.type === "instant") patch(id, () => ({ instant: { ...ev.result, elapsed_ms: ev.elapsed_ms }, confident: Boolean(ev.confident), stage: "routing" }));
      else if (ev.type === "lookup") patch(id, (t) => ({ lookups: ev.source === "instant" ? t.lookups : [...t.lookups, ev.q] }));
      else if (ev.type === "token") patch(id, (t) => ({ take: t.take + ev.t, stage: "streaming" }));
      else if (ev.type === "reset") patch(id, () => ({ take: "" }));
      else if (ev.type === "done") patch(id, () => ({ final: ev, stage: "done" }));
      else if (ev.type === "error") patch(id, () => ({ error: ev.message, stage: "done" }));
      else if (ev.type === "eof") patch(id, (t) => (t.stage === "done" ? {} : { stage: "done", final: t.final || { classic_only: true, result: t.instant } }));
    });
  };

  const stop = () => {
    abortRef.current?.();
    setTurns((prev) => prev.map((t) => (t.stage !== "done" ? { ...t, stage: "done", final: t.final || { classic_only: !t.take, result: t.take ? { say: t.take } : t.instant } } : t)));
  };

  const openPlayer = (pid, label) => {
    const row = findPlayerInState(franchiseState, pid);
    if (row) {
      setDossier(row);
      setDossierTab("overview");
    } else if (label) {
      ask(`tell me about ${label}`);
    }
  };

  const toggleLlm = async () => {
    try { setLlm(await setPuckGptLlm({ enabled: !(llm && llm.enabled) })); } catch { /* keep */ }
  };

  const stats = useMemo(() => {
    const ft = turns.map((t) => t.final?.result?.first_token_ms).filter((x) => typeof x === "number");
    return { n: turns.length, avg: ft.length ? ft.reduce((a, b) => a + b, 0) / ft.length : null };
  }, [turns]);

  const empty = turns.length === 0;
  const recent = turns.slice(-6).reverse();
  const cur = RUNDOWN.find((r) => r.key === topic) || RUNDOWN[0];
  const model = llm?.ready ? llm.model : "classic";

  return (
    <div className="game-screen pg2-screen" data-register="shell">
      <header className="pg2-board">
        <div className="pg2-board__brand">
          <Pucky size="md" title="Pucky" talking={busy} />
          <div>
            <h1>PUCK<span>GPT</span></h1>
            <p>Pucky's broadcast booth · ask anything about this save</p>
          </div>
          <span className={`pg2-onair${busy ? " is-live" : ""}`}>ON AIR</span>
        </div>
        <div className="pg2-board__led" aria-label="Session stats">
          <div><small>Calls</small><b>{String(stats.n).padStart(2, "0")}</b></div>
          <div><small>First word</small><b>{stats.avg != null ? secs(stats.avg) : "--"}</b></div>
          <div><small>Mode</small><b>{llm?.ready ? "AI" : "STAT"}</b></div>
        </div>
        <div className="pg2-board__act">
          {llm?.ready || llm?.ollama ? <ModelSwitch llm={llm} onStatus={setLlm} /> : null}
          {llm ? (
            <button type="button" className={`pg2-ai ${llm.ready ? "is-on" : llm.enabled ? "is-wait" : "is-off"}`} onClick={toggleLlm} title={llm.ready ? "Click to switch to the classic stat engine" : llm.reason || ""}>
              <i />{llm.ready ? "AI on" : llm.enabled ? "AI offline" : "AI off"}
            </button>
          ) : null}
          {!empty ? <button type="button" className="pg2-btn is-ghost" onClick={() => setTurns([])}>Clear</button> : null}
          <button type="button" className="pg2-btn is-ghost" onClick={() => setScreen(SCREENS.HUB)}>Back to hub</button>
        </div>
      </header>

      {llm && llm.enabled && !llm.ready ? <AiSetup llm={llm} onStatus={setLlm} /> : null}

      <div className="pg2-body">
        <aside className="pg2-rail">
          <h4>Tonight's rundown</h4>
          <nav className="pg2-topics">
            {RUNDOWN.map((r) => (
              <button key={r.key} type="button" className={r.key === topic ? "is-on" : ""} onClick={() => setTopic(r.key)}>
                <span>{r.icon}</span>{r.label}
              </button>
            ))}
          </nav>
          <div className="pg2-prompts">
            {cur.qs.map((q) => <button key={q} type="button" disabled={busy} onClick={() => ask(q)}>{q}</button>)}
          </div>
          {recent.length ? (
            <>
              <h4>Replay</h4>
              <div className="pg2-recent">
                {recent.map((t) => <button key={`${t.id}-${t.query}`} type="button" disabled={busy} onClick={() => ask(t.query)}>↻ {t.query}</button>)}
              </div>
            </>
          ) : null}
        </aside>

        <section className="pg2-thread" aria-live="polite">
          {empty ? (
            <div className="pg2-stage">
              <div className="pg2-stage__desk">
                <Pucky bobbing title="Pucky" />
                <div className="pg2-stage__bubble">
                  <b>Hey boss, we're live!</b>
                  <span>Ask me anything. You get the stat crew's numbers instantly, then my take.</span>
                </div>
              </div>
              <div className="pg2-tiles">
                {RUNDOWN.map((r) => (
                  <button key={r.key} type="button" className="pg2-tile" onClick={() => ask(r.qs[0])}>
                    <span className="pg2-tile__icon">{r.icon}</span>
                    <b>{r.label}</b>
                    <small>{r.qs[0]}</small>
                  </button>
                ))}
              </div>
            </div>
          ) : (
            turns.map((t) => <Turn key={t.id} turn={t} onAsk={ask} onOpenPlayer={openPlayer} model={model} />)
          )}
          <div ref={endRef} />
        </section>
      </div>

      <form className="pg2-mic" onSubmit={(e) => { e.preventDefault(); ask(query); }}>
        <span className="pg2-mic__icon" aria-hidden="true">🎙</span>
        <input
          ref={inputRef}
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder={PLACEHOLDERS[ph]}
          aria-label="Ask PuckGPT"
          maxLength={300}
        />
        {busy ? (
          <button type="button" className="pg2-go is-stop" onClick={stop}>Cut</button>
        ) : (
          <button type="submit" className="pg2-go" disabled={!query.trim()}>Go live</button>
        )}
      </form>

      {dossier ? (
        <PlayerProfileModal
          player={normalizeRosterBrowserPlayer(dossier, franchiseState, 0)}
          players={[normalizeRosterBrowserPlayer(dossier, franchiseState, 0)]}
          playerIndex={0}
          onSelectPlayer={() => {}}
          activeTab={dossierTab}
          setActiveTab={setDossierTab}
          storylines={[]}
          franchiseState={franchiseState}
          onClose={() => setDossier(null)}
        />
      ) : null}
    </div>
  );
}
