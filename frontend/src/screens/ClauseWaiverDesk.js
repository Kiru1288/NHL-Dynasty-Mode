import React, { useEffect, useMemo, useRef, useState } from "react";
import PlayerHeadshot from "../components/PlayerHeadshot";
import { askClauseWaiver, getClauseDesk } from "../services/franchiseService";
import { ensurePlayerHeadshotFields } from "../utils/playerHeadshots";
import { resolveFranchiseTeamLogo } from "../utils/teamLogos";
import "./ClauseWaiverDesk.css";

const pct = (v) => (v == null ? "—" : Math.round(Number(v) * 100) + "%");
const mood = (v) => (v >= 0.6 ? "good" : v >= 0.35 ? "even" : "poor");
const verdict = (v) => (v >= 0.6 ? "Likely yes" : v >= 0.35 ? "Could go either way" : v >= 0.145 ? "Probably no" : "Almost surely no");
const STATUS = { granted: "Said yes", declined: "Said no" };
const CLAUSE = { NMC: "No-move", NTC: "No-trade", "M-NTC": "Partial no-trade" };
const SHOW = [
  { key: "best", label: "Best odds" },
  { key: "contend", label: "Contenders" },
  { key: "all", label: "All clubs" },
];

function message(err) {
  const detail = err?.response?.data?.detail;
  return (typeof detail === "string" ? detail : detail?.message) || "Could not reach the player. Try again.";
}

function answerTitle(result) {
  const yes = (result.answers || []).filter((a) => a.accepted).length;
  const no = (result.answers || []).length - yes;
  if (yes && no) return `Yes to ${yes}, no to ${no}`;
  if (result.named_team_ids?.length) return "Only to certain clubs";
  return result.accepted ? "He said yes" : "He said no";
}

function Face({ player }) {
  return (
    <span className="tpd-face">
      <PlayerHeadshot size="sm" player={ensurePlayerHeadshotFields({ player_id: player.id, name: player.name, position: player.pos, headshot_url: player.headshot })} />
    </span>
  );
}

function Logo({ club }) {
  const src = resolveFranchiseTeamLogo({ team_id: club.team_id, abbreviation: club.abbr, name: club.name }, club.name);
  return src ? <img className="tpd-logo" src={src} alt="" /> : <b className="tpd-logo">{club.abbr}</b>;
}

export default function ClauseWaiverDesk({ initialPlayerId = "", onClose, onChanged }) {
  const dialog = useRef(null);
  const [desk, setDesk] = useState(null);
  const [playerId, setPlayerId] = useState(initialPlayerId);
  const [picked, setPicked] = useState([]);
  const [show, setShow] = useState("best");
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);

  useEffect(() => {
    const node = dialog.current;
    node.showModal();
    node.focus();
    return () => node.close();
  }, []);

  useEffect(() => {
    let alive = true;
    setError("");
    getClauseDesk(playerId)
      .then((d) => { if (alive) { setDesk(d); setPicked([]); } })
      .catch((e) => { if (alive) setError(message(e)); });
    return () => { alive = false; };
  }, [playerId]);

  const detail = desk?.detail;
  const general = detail?.general;
  const grid = useMemo(() => [...(detail?.grid || [])].sort((a, b) => (b.chance || 0) - (a.chance || 0)), [detail]);
  const open = grid.filter((r) => r.state === "approved" || r.state === "waived");
  const asking = grid.filter((r) => r.state === "ask");
  const refused = grid.filter((r) => r.state === "declined");
  const listed = show === "contend" ? asking.filter((r) => r.direction === "contend") : show === "best" ? asking.slice(0, 9) : asking;
  const shownPlayer = playerId || desk?.player_id;
  const loading = Boolean(desk && playerId && desk.player_id !== playerId && !error);
  const toggle = (tid) => setPicked((prev) => (prev.includes(tid) ? prev.filter((x) => x !== tid) : [...prev, tid]));

  async function ask(scope) {
    if (busy || !desk?.player_id) return;
    setBusy(scope);
    setError("");
    try {
      const out = await askClauseWaiver({ player_id: desk.player_id, scope, team_ids: scope === "teams" ? picked : [] });
      setDesk(out);
      setPicked([]);
      setResult(out.decision);
      onChanged?.();
    } catch (e) {
      setError(message(e));
    } finally {
      setBusy("");
    }
  }

  const abbr = (tid) => grid.find((r) => String(r.team_id) === String(tid))?.abbr || tid;

  return (
    <dialog className="tpd" ref={dialog} tabIndex={-1} aria-labelledby="tpd-title"
      onCancel={(e) => { e.preventDefault(); onClose(); }} onKeyDown={(e) => e.stopPropagation()}>
      <header className="tpd-top">
        <h2 id="tpd-title">Ask a player to waive</h2>
        {desk?.window?.ends_label ? <p>A yes lasts until {desk.window.ends_label}</p> : null}
        <button type="button" className="tpd-close" onClick={onClose}>Close</button>
      </header>

      {error ? <p role="alert" className="tpd-error">{error}</p> : null}
      {!desk && !error ? <p className="tpd-empty">Loading your protected players…</p> : null}
      {desk && !desk.players.length ? (
        <p className="tpd-empty">Nobody on your NHL roster has trade protection. You can trade any of them.</p>
      ) : null}

      {desk?.players?.length ? (
        <div className="tpd-main">
          <nav className="tpd-list" aria-label="Protected players">
            {desk.players.map((p) => (
              <button key={p.id} type="button" aria-pressed={p.id === shownPlayer}
                onClick={() => { setResult(null); setPlayerId(p.id); }}>
                <Face player={p} />
                <span className="tpd-who">
                  <strong>{p.name}</strong>
                  <small>{CLAUSE[p.clause] || p.clause} · ${Number(p.cap || 0).toFixed(1)}M · {p.years}y</small>
                </span>
                {STATUS[p.consent?.status] ? <em className={"is-" + p.consent.status}>{STATUS[p.consent.status]}</em> : null}
              </button>
            ))}
          </nav>

          {detail ? (
            <section className={"tpd-detail" + (loading ? " is-loading" : "")} aria-busy={loading}>
              <div className="tpd-hero">
                <div className="tpd-id">
                  <h3>{detail.player?.name}</h3>
                  <p>{detail.summary}</p>
                </div>
                <div className={"tpd-odds is-" + mood(general?.chance || 0)}>
                  <b>{pct(general?.chance)}</b>
                  <span>{verdict(general?.chance || 0)}<small>to a trade anywhere</small></span>
                </div>
                <button type="button" className="tpd-go" disabled={Boolean(busy) || !general?.can_ask} onClick={() => ask("any")}>
                  {busy === "any" ? "Asking him…" : "Ask: any club"}
                </button>
              </div>

              {result ? (
                <div role="status" className={"tpd-answer " + (result.accepted ? "is-yes" : "is-no")}>
                  <strong>{answerTitle(result)}</strong>
                  {result.answers?.length ? (
                    <ul>
                      {result.answers.map((a) => (
                        <li key={a.team_id} className={a.accepted ? "is-yes" : "is-no"}><b>{abbr(a.team_id)}</b> {a.accepted ? "Yes" : "No"}: {a.reason}</li>
                      ))}
                    </ul>
                  ) : <p>{result.message}</p>}
                </div>
              ) : null}
              {!result && !general?.can_ask && general?.reason ? <p className="tpd-locked">{general.reason}</p> : null}

              {general?.factors?.length ? (
                <div className="tpd-mind">
                  <h4>What he is thinking</h4>
                  <ul>
                    {general.factors.map((f) => (
                      <li key={f.text} className={f.good ? "is-good" : "is-bad"}><b>{f.good ? "+" : "−"}{f.points}</b>{f.text}</li>
                    ))}
                  </ul>
                </div>
              ) : null}

              <div className="tpd-clubs">
                <div className="tpd-bar">
                  <h4>Or ask about certain clubs</h4>
                  <div role="group" aria-label="Which clubs to show">
                    {SHOW.map((s) => (
                      <button key={s.key} type="button" aria-pressed={show === s.key} onClick={() => setShow(s.key)}>{s.label}</button>
                    ))}
                  </div>
                </div>
                {listed.length ? (
                  <div className="tpd-grid">
                    {listed.map((r) => (
                      <button key={r.team_id} type="button" className={"tpd-club is-" + mood(r.chance || 0)}
                        aria-pressed={picked.includes(r.team_id)} onClick={() => toggle(r.team_id)}>
                        <Logo club={r} />
                        <span className="tpd-club-name"><strong>{r.name || r.abbr}</strong><b>{pct(r.chance)}</b></span>
                        <span className="tpd-why">
                          {r.pros?.[0] ? <small className="is-good">+ {r.pros[0]}</small> : null}
                          {r.cons?.[0] ? <small className="is-bad">− {r.cons[0]}</small> : r.pros?.[1] ? <small className="is-good">+ {r.pros[1]}</small> : null}
                        </span>
                      </button>
                    ))}
                  </div>
                ) : <p className="tpd-none">{asking.length ? "No contenders left to ask about." : "No clubs left to ask about."}</p>}
                {open.length ? <p className="tpd-line is-yes"><b>No need to ask ({open.length})</b> {open.map((r) => r.abbr).join(", ")}</p> : null}
                {refused.length ? <p className="tpd-line is-no"><b>Said no ({refused.length})</b> {refused.map((r) => r.abbr).join(", ")}{refused[0].reask_after_label ? `. Ask again after ${refused[0].reask_after_label}, or sooner if things change` : ""}</p> : null}
              </div>

              <footer className="tpd-foot">
                <small>Each ask costs a little of his trust. A no costs more.</small>
                {picked.length ? <button type="button" className="tpd-clear" onClick={() => setPicked([])}>Clear</button> : null}
                <button type="button" className="tpd-go" disabled={Boolean(busy) || !picked.length} onClick={() => ask("teams")}>
                  {busy === "teams" ? "Asking him…" : picked.length ? `Ask about ${picked.length === 1 ? abbr(picked[0]) : picked.length + " clubs"}` : "Pick a club first"}
                </button>
              </footer>
            </section>
          ) : null}
        </div>
      ) : null}
    </dialog>
  );
}
