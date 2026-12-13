import React from "react";
import { createPortal } from "react-dom";
import { executeCapPlot, getCapPlotOptions } from "../../services/franchiseService";

/**
 * The cap-dump plot planning board (backend: services/cap_plot.py).
 * Six choices, a live read on success and suspicion, a two-step confirm, then the outcome.
 */
function PixelMeter({ pct, tone = "risk", segments = 20 }) {
  const on = Math.round((Math.max(0, Math.min(100, Number(pct) || 0)) / 100) * segments);
  return (
    <div className={`plot-pixmeter is-${tone}`} aria-hidden="true">
      {Array.from({ length: segments }, (_, i) => <i key={i} className={i < on ? "is-on" : ""} />)}
    </div>
  );
}

function money(m) {
  const n = Number(m);
  return Number.isFinite(n) && n > 0 ? `$${n.toFixed(2)}M` : "—";
}

/** Outcome screen: front page, money + odds, the inquiry, the plan, the fallout. */
function PlotOutcome({ result, data, onClose }) {
  const done = result.outcome === "done";
  const name = result.player_name || data?.player_name || "Him";
  const inv = result.investigation || null;
  const odds = result.odds || {};
  const recap = Array.isArray(result.plan_recap) ? result.plan_recap : [];
  const fallout = Array.isArray(result.fallout) ? result.fallout : [];
  const years = Number(result.years_left || data?.years_left || 0);
  const headline = done
    ? `${name} dies in ${result.cause || "a tragic accident"}`
    : `${name} survives 'freak' incident`;
  const deck = done
    ? `${result.team_name ? `The ${result.team_name} are` : "The team is"} in mourning. Police call the circumstances "unusual".`
    : `He walked away shaken, asked for a trade, and police want to talk to everyone at the rink.`;
  const detective = inv?.detective || "A detective";
  const initials = detective.replace(/^(Inspector|Detective|Sergeant|Det\.)\s+/i, "").split(" ").map((w) => w[0]).join("").slice(0, 2);

  return (
    <div className={`plot-out ${done ? "is-done" : "is-failed"}`}>
      <section className="plot-out__front">
        <div className="plot-out__masthead">
          <span>The Daily Faceoff</span>
          <em>Late edition · Breaking</em>
        </div>
        <h2 className="plot-out__headline">{headline}</h2>
        <p className="plot-out__deck">{deck}</p>
        <div className={`plot-out__stamp ${done ? "is-done" : "is-failed"}`}>{done ? "It's done." : "It didn't work."}</div>
      </section>

      <section className="plot-out__tiles">
        {done ? (
          <>
            <div className="plot-out__tile is-good"><span>Cap freed</span><b>{money(result.cap_freed_m)}</b><small>per season</small></div>
            <div className="plot-out__tile is-good"><span>Off the books</span><b>{money(result.cap_freed_total_m)}</b><small>{years > 0 ? `over ${years} ${years === 1 ? "season" : "seasons"}` : "total"}</small></div>
          </>
        ) : (
          <>
            <div className="plot-out__tile is-bad"><span>Still on your cap</span><b>{money(result.cap_hit_m)}</b><small>per season</small></div>
            <div className="plot-out__tile is-bad"><span>New problem</span><b>Trade ask</b><small>formal demand</small></div>
          </>
        )}
        <div className="plot-out__tile"><span>Odds it worked</span><b>{odds.success_pct ?? "—"}%</b><small>what you planned for</small></div>
        <div className="plot-out__tile is-bad"><span>Heat now</span><b>{inv?.heat_pct ?? odds.caught_pct ?? "—"}%</b><small>chance you're caught</small></div>
      </section>

      <section className="plot-out__card plot-out__case">
        <header><span className="plot-lab">Open inquiry</span><h3>The investigation</h3></header>
        {inv ? (
          <>
            <div className="plot-out__det">
              <div className="plot-out__badge" aria-hidden="true">{initials || "?"}</div>
              <div>
                <strong>{detective}</strong>
                <small>{inv.kind === "death" ? "Suspicious death" : "Attempted harm"} · {inv.player || name}</small>
              </div>
            </div>
            <div className="plot-out__meter">
              <span>Heat</span>
              <PixelMeter pct={inv.heat_pct} tone="risk" />
              <b>{inv.heat_pct}%</b>
            </div>
            <div className="plot-out__meter">
              <span>Case progress</span>
              <PixelMeter pct={inv.progress_pct} tone="go" />
              <b>{inv.progress_pct}%</b>
            </div>
            <p className="plot-out__verdict">
              {inv.days_to_verdict != null ? <>Verdict in about <b>{inv.days_to_verdict} days</b>. </> : null}
              When the inquiry closes there's a <b>{inv.heat_pct}%</b> chance it lands on you. If it does, the GM is arrested and this save is over.
            </p>
          </>
        ) : (
          <p className="plot-out__verdict">No one is looking. Yet.</p>
        )}
      </section>

      <section className="plot-out__card plot-out__plan">
        <header><span className="plot-lab">How you did it</span><h3>The plan</h3></header>
        <ol>
          {recap.map((r, i) => (
            <li key={r.stage || i}>
              <em>{i + 1}</em>
              <div><span>{r.stage}</span><strong>{r.choice}</strong>{r.blurb ? <small>{r.blurb}</small> : null}</div>
            </li>
          ))}
          {!recap.length ? <li><div><strong>Details redacted.</strong></div></li> : null}
        </ol>
      </section>

      <section className="plot-out__card plot-out__fallout">
        <header><span className="plot-lab">What happens now</span><h3>Fallout</h3></header>
        <ul>
          {fallout.map((f, i) => <li key={i}>{f}</li>)}
          {result.blackmailer ? <li className="is-warn">Someone else knows. Keep money aside.</li> : null}
          <li>Another "accident" is off the table for three seasons. People notice patterns.</li>
        </ul>
        <button type="button" className="plot-go" onClick={onClose}>Close the folder</button>
      </section>
    </div>
  );
}

/** Frame-job outcome: same front page, but the story is his arrest (or your exposure). */
function FrameOutcome({ result, data, onClose }) {
  const stuck = result.outcome === "stuck";
  const name = result.player_name || data?.player_name || "He";
  const odds = result.odds || {};
  const recap = Array.isArray(result.plan_recap) ? result.plan_recap : [];
  const fallout = Array.isArray(result.fallout) ? result.fallout : [];
  const years = Number(result.years_left || data?.years_left || 0);
  const charge = String(result.charge_label || "a crime");
  const chargeLc = charge.charAt(0).toLowerCase() + charge.slice(1);
  const headline = stuck ? `${name} charged with ${chargeLc}` : `GM exposed for framing ${name}`;
  const deck = stuck
    ? `${result.team_name ? `The ${result.team_name}` : "The club"} voided his contract within the hour. "We hold our players to a higher standard," the GM said.`
    : "Investigators say the evidence was planted. The league calls it the worst front-office scandal in its history.";
  return (
    <div className={`plot-out ${stuck ? "is-done" : "is-failed"}`}>
      <section className="plot-out__front">
        <div className="plot-out__masthead">
          <span>The Daily Faceoff</span>
          <em>Late edition · Breaking</em>
        </div>
        <h2 className="plot-out__headline">{headline}</h2>
        <p className="plot-out__deck">{deck}</p>
        <div className={`plot-out__stamp ${stuck ? "is-done" : "is-failed"}`}>{stuck ? "It stuck." : "Busted."}</div>
      </section>

      <section className="plot-out__tiles">
        {stuck ? (
          <>
            <div className="plot-out__tile is-good"><span>Cap freed</span><b>{money(result.cap_freed_m)}</b><small>per season</small></div>
            <div className="plot-out__tile is-good"><span>Voided</span><b>{money(result.cap_freed_total_m)}</b><small>{years > 0 ? `over ${years} ${years === 1 ? "season" : "seasons"}` : "total"}</small></div>
          </>
        ) : (
          <>
            <div className="plot-out__tile is-bad"><span>Still on your cap</span><b>{money(result.cap_hit_m)}</b><small>per season</small></div>
            <div className="plot-out__tile is-bad"><span>GM reputation</span><b>Ruined</b><small>forever</small></div>
          </>
        )}
        <div className="plot-out__tile"><span>Odds it stuck</span><b>{odds.success_pct ?? "—"}%</b><small>what you planned for</small></div>
        <div className="plot-out__tile is-bad">
          <span>{stuck ? "Could unravel" : "Traced to you"}</span>
          <b>{stuck ? `${result.exposure_pct ?? odds.caught_pct ?? "—"}%` : "100%"}</b>
          <small>{stuck ? "over the next weeks" : "everyone knows"}</small>
        </div>
      </section>

      <section className="plot-out__card plot-out__case">
        <header><span className="plot-lab">{stuck ? "The charge" : "The scandal"}</span><h3>{stuck ? charge : "Disgraced"}</h3></header>
        <p className="plot-out__verdict">
          {stuck ? (
            <>His contract is void under the morals clause. If the truth comes out, there's a <b>{result.exposure_pct ?? odds.caught_pct}%</b> chance this lands on you: your reputation is ruined for good and his whole contract comes back as dead cap.</>
          ) : (
            <>Your GM reputation is ruined for good. Agents won't call back, free agents won't sign, and every GM charges you a premium in trades. The save goes on. Your name doesn't recover.</>
          )}
        </p>
      </section>

      <section className="plot-out__card plot-out__plan">
        <header><span className="plot-lab">How you did it</span><h3>The setup</h3></header>
        <ol>
          {recap.map((r, i) => (
            <li key={r.stage || i}>
              <em>{i + 1}</em>
              <div><span>{r.stage}</span><strong>{r.choice}</strong>{r.blurb ? <small>{r.blurb}</small> : null}</div>
            </li>
          ))}
          {!recap.length ? <li><div><strong>Details redacted.</strong></div></li> : null}
        </ol>
      </section>

      <section className="plot-out__card plot-out__fallout">
        <header><span className="plot-lab">What happens now</span><h3>Fallout</h3></header>
        <ul>
          {fallout.map((f, i) => <li key={i}>{f}</li>)}
        </ul>
        <button type="button" className="plot-go" onClick={onClose}>Close the folder</button>
      </section>
    </div>
  );
}

const LEGACY_COMBOS = [
  { when: { accomplice: "fixer", tracks: "burner" }, suspicion: -0.04 },
  { when: { accomplice: "equipment", tracks: "none" }, suspicion: 0.1 },
  { when: { cover: "rumours", alibi: "home" }, suspicion: 0.08 },
];

export default function CapPlotRoom({ playerId, mode = "", onClose, onDone }) {
  const [data, setData] = React.useState(null);
  const [plan, setPlan] = React.useState({});
  const [armed, setArmed] = React.useState(false);
  const [busy, setBusy] = React.useState(false);
  const [result, setResult] = React.useState(null);
  const [error, setError] = React.useState("");

  React.useEffect(() => {
    let off = false;
    getCapPlotOptions(playerId, mode)
      .then((d) => !off && setData(d))
      .catch((e) => !off && setError(String(e?.message || "The burner phone isn't answering.")));
    return () => {
      off = true;
    };
  }, [playerId, mode]);

  React.useEffect(() => {
    const onKey = (e) => e.key === "Escape" && !busy && onClose?.();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [busy, onClose]);

  const stages = data?.stages || [];
  const complete = stages.length > 0 && stages.every((s) => plan[s.id]);
  let success = Number(data?.base_success || 0.62);
  let suspicion = Number(data?.base_suspicion || 0.24) + Number(data?.motive || 0);
  stages.forEach((s) => {
    const o = s.options.find((x) => x.id === plan[s.id]);
    if (o) {
      success += o.success;
      suspicion += o.suspicion;
    }
  });
  const frame = mode === "frame" || data?.mode === "frame";
  (Array.isArray(data?.combos) ? data.combos : LEGACY_COMBOS).forEach((c) => {
    if (Object.entries(c.when || {}).every(([k, v]) => plan[k] === v)) {
      success += Number(c.success || 0);
      suspicion += Number(c.suspicion || 0);
    }
  });
  success = frame ? Math.max(0.12, Math.min(0.88, success)) : Math.max(0.15, Math.min(0.92, success));
  suspicion = Math.max(Number(data?.min_suspicion || 0.14), Math.min(0.95, suspicion));

  const go = async () => {
    if (!armed) {
      setArmed(true);
      return;
    }
    setBusy(true);
    setError("");
    try {
      const res = await executeCapPlot({ player_id: playerId, plan, confirm: true, mode: frame ? "frame" : "" });
      if (res?.ok) {
        setResult(res);
        onDone?.(res);
      } else {
        setError(res?.reason || "It fell apart before it started.");
      }
    } catch (e) {
      setError(String(e?.message || "Something went wrong."));
    } finally {
      setBusy(false);
    }
  };

  const body = (
    <div className={`plot${frame ? " plot--frame" : ""}`} role="dialog" aria-modal="true" aria-label={frame ? "The setup" : "The plan"}>
      <header className="plot-bar">
        <div>
          <span>{frame ? "Anonymous tip line · do not trace" : "Off the books · strictly confidential"}</span>
          <strong>{data?.player_name ? (frame ? `Framing ${data.player_name}` : `The ${data.player_name} problem`) : frame ? "The setup" : "The plan"}</strong>
        </div>
        <button type="button" className="plot-close" disabled={busy} onClick={onClose}>
          {result ? "Leave" : "Forget I said anything"} ✕
        </button>
      </header>
      {error ? <p className="plot-error">{error}</p> : null}
      {!data ? (
        <p className="plot-note">Opening the folder…</p>
      ) : data.ok === false ? (
        <p className="plot-note">{data.reason || "Not possible right now."}</p>
      ) : result ? (
        result.mode === "frame" ? <FrameOutcome result={result} data={data} onClose={onClose} /> : <PlotOutcome result={result} data={data} onClose={onClose} />
      ) : (
        <div className="plot-board">
          <section className="plot-file">
            <span className="plot-lab">{frame ? "The mark" : "The target"}</span>
            <h2>{data.player_name}</h2>
            <p>
              ${Number(data.cap_hit_m).toFixed(2)}M a year · {data.years_left} more {data.years_left === 1 ? "year" : "years"}
            </p>
            <p className="plot-note">
              Motive on paper: {Math.round(Number(data.motive) * 100)}%.{" "}
              {frame ? "The more he's overpaid, the harder the league asks who benefits." : "The more he's overpaid, the more obvious you look."}
            </p>
            {frame && data.disgraced ? <p className="plot-blocked">Your name is already mud. There's nothing left to ruin.</p> : null}
            {data.blocked ? <p className="plot-blocked">{data.blocked}</p> : null}
            {data.investigation ? (
              <p className="plot-blocked">
                Open inquiry ({data.investigation.detective}) · heat {data.investigation.heat_pct}% · {data.investigation.progress_pct}% through
              </p>
            ) : null}
            <div className="plot-meters">
              <div>
                <span>{frame ? "Chance it sticks" : "Chance it works"}</span>
                <i><b className="is-go" style={{ width: `${Math.round(success * 100)}%` }} /></i>
                <strong>{Math.round(success * 100)}%</strong>
              </div>
              <div>
                <span>{frame ? "Chance it's traced to you" : "Chance you get caught"}</span>
                <i><b className="is-risk" style={{ width: `${Math.round(suspicion * 100)}%` }} /></i>
                <strong>{Math.round(suspicion * 100)}%</strong>
              </div>
            </div>
            <p className="plot-warn">
              {frame
                ? "If it falls apart, or the truth comes out later, your GM reputation is ruined forever. The save goes on with your name in the mud."
                : "If you're caught, the GM is arrested and this save is over. You'll have to start a new franchise."}
            </p>
            <button type="button" className={`plot-go${armed ? " is-armed" : ""}`} disabled={!complete || busy || Boolean(data.blocked)} onClick={go}>
              {busy ? "…" : armed ? (frame ? "Last chance. Make the call." : "Last chance. Go through with it.") : complete ? (frame ? "Make the call" : "Go through with it") : "Finish the plan first"}
            </button>
            {armed ? (
              <button type="button" className="plot-abort" onClick={() => setArmed(false)}>
                Wait, no
              </button>
            ) : null}
          </section>
          <section className="plot-steps">
            {stages.map((s, i) => (
              <div key={s.id} className="plot-step">
                <span className="plot-lab">
                  {i + 1} · {s.title}
                </span>
                <div className="plot-opts">
                  {s.options.map((o) => (
                    <button
                      key={o.id}
                      type="button"
                      className={plan[s.id] === o.id ? "is-on" : ""}
                      onClick={() => {
                        setArmed(false);
                        setPlan((p) => ({ ...p, [s.id]: o.id }));
                      }}
                    >
                      <b>{o.label}</b>
                      <small>{o.blurb}</small>
                    </button>
                  ))}
                </div>
              </div>
            ))}
          </section>
        </div>
      )}
    </div>
  );
  return typeof document !== "undefined" ? createPortal(body, document.body) : body;
}

/** Shown everywhere once the GM is arrested: the save is over. */
export function CapPlotGameOver({ info, onNewGame }) {
  if (!info) return null;
  const body = (
    <div className="plot plot--over" role="alertdialog" aria-modal="true" aria-label="Game over">
      <div className="plot-over">
        <span className="plot-lab">Breaking news</span>
        <h1>{info.headline || "GM arrested"}</h1>
        <p>{info.summary}</p>
        <button type="button" className="plot-go" onClick={onNewGame}>
          Start a new franchise
        </button>
      </div>
    </div>
  );
  return typeof document !== "undefined" ? createPortal(body, document.body) : body;
}
