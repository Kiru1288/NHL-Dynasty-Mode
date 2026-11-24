import React from "react";
import { createPortal } from "react-dom";
import { auditBooks, getEspionageRoom, hireEspionage } from "../../services/franchiseService";

/**
 * The back room (backend: services/espionage.py).
 * Hire someone to dig up dirt on a rival GM, watch your infamy, and audit your own books
 * for "anonymous" money a rival might be using to groom you.
 */

const ASSET_ICON = { insider: "🗂️", investigator: "🔭", lover: "🍸", hacker: "📱" };

function Meter({ pct, tone = "risk", segments = 16 }) {
  const on = Math.round((Math.max(0, Math.min(100, Number(pct) || 0)) / 100) * segments);
  return (
    <div className={`spy-meter is-${tone}`} aria-hidden="true">
      {Array.from({ length: segments }, (_, i) => <i key={i} className={i < on ? "is-on" : ""} />)}
    </div>
  );
}

function money(n) {
  const v = Number(n) || 0;
  if (Math.abs(v) >= 1e6) return `$${(v / 1e6).toFixed(2)}M`;
  return `$${Math.round(v / 1000)}K`;
}

function errText(e) {
  return e?.response?.data?.detail || e?.message || "Something went wrong.";
}

export default function BackRoom({ onClose }) {
  const [data, setData] = React.useState(null);
  const [error, setError] = React.useState("");
  const [busy, setBusy] = React.useState(false);
  const [teamId, setTeamId] = React.useState("");
  const [asset, setAsset] = React.useState("");
  const [confirm, setConfirm] = React.useState(false);
  const [auditMsg, setAuditMsg] = React.useState(null);

  const load = React.useCallback(async () => {
    try {
      const d = await getEspionageRoom();
      setData(d);
      setError("");
    } catch (e) {
      setError(errText(e));
    }
  }, []);

  React.useEffect(() => { load(); }, [load]);
  React.useEffect(() => {
    const onKey = (e) => { if (e.key === "Escape" && !busy) onClose?.(); };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [busy, onClose]);
  React.useEffect(() => { setConfirm(false); }, [teamId, asset]);

  const targets = data?.targets || [];
  const target = targets.find((t) => t.team_id === teamId) || null;
  const pick = (data?.assets || []).find((a) => a.id === asset) || null;
  const infamy = (data?.infamy_pct || 0) / 100;

  // Same adjustments the server makes (GM paranoia, your infamy, repeat targets).
  const est = React.useMemo(() => {
    if (!target || !pick) return null;
    const para = (target.paranoia_pct / 100) * 0.08;
    const succ = Math.max(0.15, Math.min(0.92, pick.success_pct / 100 - para * 0.8));
    const catchP = Math.max(0.03, Math.min(0.75, pick.catch_pct / 100 + para + 0.15 * infamy + 0.08 * (target.times_targeted || 0)));
    return { succ: Math.round(succ * 100), catch: Math.round(catchP * 100) };
  }, [target, pick, infamy]);

  const canAfford = pick ? (data?.budget_left || 0) >= pick.cost : false;
  const blocked = Boolean(data?.active_op);

  const doHire = async () => {
    if (!confirm) { setConfirm(true); return; }
    setBusy(true);
    try {
      const d = await hireEspionage({ team_id: teamId, asset });
      setData(d);
      setAsset("");
      setConfirm(false);
      setError("");
    } catch (e) {
      setError(errText(e));
    } finally {
      setBusy(false);
    }
  };

  const doAudit = async () => {
    setBusy(true);
    try {
      const r = await auditBooks();
      setAuditMsg({ found: r.found, text: r.message });
      if (r.room) setData(r.room);
      setError("");
    } catch (e) {
      setError(errText(e));
    } finally {
      setBusy(false);
    }
  };

  const node = (
    <div className="spy" role="dialog" aria-modal="true" aria-label="The back room">
      <header className="spy-bar">
        <div className="spy-plate" aria-hidden="true"><span>THE</span><b>BACK ROOM</b></div>
        <div className="spy-stat">
          <span>Your infamy</span>
          <Meter pct={data?.infamy_pct || 0} tone="risk" />
          <em>{data?.infamy_label || "—"}{data?.league_markup_pct ? ` · every GM charges you +${data.league_markup_pct}%` : ""}</em>
        </div>
        <div className="spy-stat is-cash">
          <span>Off-book money</span>
          <b>{data ? money(data.budget_left) : "—"}</b>
          <em>comes out of the scouting budget</em>
        </div>
        <button type="button" className="spy-close" disabled={busy} onClick={onClose}>Leave ✕</button>
      </header>

      {error ? <p className="spy-error">{error}</p> : null}
      {!data ? <p className="spy-note">Pulling the files…</p> : (
        <div className="spy-grid">
          <section className="spy-col spy-targets">
            <h3 className="spy-h"><span>01</span>Pick a GM</h3>
            <div className="spy-list">
              {targets.map((t) => (
                <button key={t.team_id} type="button" className={`spy-gm${t.team_id === teamId ? " is-on" : ""}`} onClick={() => setTeamId(t.team_id)}>
                  <b className="spy-gm__abbr">{t.abbr}</b>
                  <span className="spy-gm__who"><strong>{t.gm}</strong><small>{t.team_name}</small></span>
                  <span className="spy-gm__tags">
                    {t.leverage ? <i className="is-good">−{t.leverage.discount_pct}%</i> : null}
                    {t.grudge ? <i className="is-bad">+{t.grudge.markup_pct}%</i> : null}
                    {t.times_targeted ? <i>×{t.times_targeted}</i> : null}
                  </span>
                </button>
              ))}
            </div>
          </section>

          <section className="spy-col spy-plan">
            {!target ? (
              <div className="spy-empty">
                <h3>Everybody has something to hide.</h3>
                <p>Pick a rival GM. Dig something up. If it lands, his players come cheap for a while. If you get caught, the whole league finds out, every GM charges you more, and he turns it around on you.</p>
              </div>
            ) : (
              <>
                <div className="spy-file">
                  <span className="spy-file__tab">Subject</span>
                  <h2>{target.gm}</h2>
                  <p>General manager, {target.team_name}</p>
                  <div className="spy-file__row">
                    <div><span>How careful he is</span><Meter pct={target.paranoia_pct} tone="cool" segments={10} /></div>
                    <div><span>Status</span>
                      <b>{target.leverage ? `You own him: −${target.leverage.discount_pct}% · ${target.leverage.days_left}d · ${target.leverage.uses_left} trade${target.leverage.uses_left === 1 ? "" : "s"}`
                        : target.grudge ? `He hates you: +${target.grudge.markup_pct}% · ${target.grudge.days_left}d` : "Clean slate"}</b>
                    </div>
                  </div>
                </div>

                <h3 className="spy-h"><span>02</span>Who do you send?</h3>
                <div className="spy-assets">
                  {(data.assets || []).map((a) => (
                    <button key={a.id} type="button" className={`spy-asset${a.id === asset ? " is-on" : ""}`} onClick={() => setAsset(a.id)}>
                      <em aria-hidden="true">{ASSET_ICON[a.id] || "?"}</em>
                      <strong>{a.label}</strong>
                      <small>{a.blurb}</small>
                      <span className="spy-asset__nums"><b>{money(a.cost)}</b><i>{a.success_pct}% dirt</i><i className="is-bad">{a.catch_pct}% caught</i></span>
                    </button>
                  ))}
                </div>

                <div className="spy-go">
                  <div className="spy-odds">
                    <div><span>Finds dirt</span><Meter pct={est?.succ || 0} tone="good" /><b>{est ? `${est.succ}%` : "—"}</b></div>
                    <div><span>Gets caught</span><Meter pct={est?.catch || 0} tone="risk" /><b>{est ? `${est.catch}%` : "—"}</b></div>
                  </div>
                  <p className="spy-go__note">
                    {blocked ? "You already have someone in the field."
                      : !pick ? "Pick who to send."
                        : !canAfford ? "Not enough off-book money."
                          : confirm ? `Last chance. ${money(pick.cost)} disappears from the scouting budget.`
                            : "When the file comes back you decide how hard to lean on him."}
                  </p>
                  <button type="button" className={`spy-btn${confirm ? " is-danger" : ""}`} disabled={busy || blocked || !pick || !canAfford} onClick={doHire}>
                    {confirm ? "Do it" : "Send them in"}
                  </button>
                </div>
              </>
            )}
          </section>

          <section className="spy-col spy-side">
            <div className="spy-card">
              <h3 className="spy-h"><span>◉</span>In the field</h3>
              {data.active_op ? (
                <>
                  <p><b>{data.active_op.asset}</b> is on {data.active_op.gm} ({data.active_op.team_name}).</p>
                  <Meter pct={data.active_op.progress_pct} tone="cool" />
                  <small>Report in {data.active_op.days_left} sim {data.active_op.days_left === 1 ? "day" : "days"}.</small>
                </>
              ) : <p className="spy-dim">Nobody out right now.</p>}
            </div>

            <div className="spy-card is-audit">
              <h3 className="spy-h"><span>$</span>Check your own books</h3>
              <p>Rivals play this game too. If money is showing up in your budget that you can't explain, someone may be setting you up. A forensic audit costs {money(data.audit?.cost)}.</p>
              {auditMsg ? <p className={`spy-audit-msg${auditMsg.found ? " is-found" : ""}`}>{auditMsg.text}</p> : null}
              <button type="button" className="spy-btn is-small" disabled={busy || (data.audit?.ready_in || 0) > 0} onClick={doAudit}>
                {(data.audit?.ready_in || 0) > 0 ? `Ready in ${data.audit.ready_in}d` : "Audit the books"}
              </button>
            </div>

            {(data.squeezed_by || []).length ? (
              <div className="spy-card is-bad">
                <h3 className="spy-h"><span>!</span>They have dirt on you</h3>
                {data.squeezed_by.map((s) => <p key={s.team_name}><b>{s.team_name}</b> gets your players cheap for {s.days_left} more days.</p>)}
              </div>
            ) : null}

            <div className="spy-card">
              <h3 className="spy-h"><span>≡</span>The file cabinet</h3>
              {(data.history || []).length ? (
                <ul className="spy-log">
                  {data.history.map((h, i) => (
                    <li key={`${h.day}-${i}`} className={`is-${h.outcome}`}>
                      <b>{h.outcome === "dirt" ? "Dirt" : h.outcome === "caught" ? "Caught" : "Nothing"}</b>
                      <span>{h.gm} · {h.asset}</span>
                    </li>
                  ))}
                </ul>
              ) : <p className="spy-dim">Empty. For now.</p>}
              {(data.news || []).length ? (
                <ul className="spy-log is-news">
                  {data.news.map((n, i) => <li key={`n${i}`}><span>{n.headline}</span></li>)}
                </ul>
              ) : null}
            </div>
          </section>
        </div>
      )}
    </div>
  );
  return createPortal(node, document.body);
}
