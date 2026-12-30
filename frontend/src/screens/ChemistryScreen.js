import React, { useEffect, useMemo, useState } from "react";
import DeskButton from "../components/desks/Desks";
import { useGameUI } from "../game/GameUIContext";
import { getFranchiseChemistry } from "../services/franchiseService";
import { SCREENS } from "../game/constants";
import { resolveFranchiseTeamLogo } from "../utils/teamLogos";
import { CHEMISTRY_BANDS, chemistryLabel, chemistryTone } from "../utils/chemistryScale";

/* Room Chemistry — Double Dash layout (chx-*). Hero with the room pulse and what it
   means, a "what to do" panel built from the report, then units, goalies,
   connections and pressure. Old chemistry-* classes are not used here, so none of
   the legacy link-line decorations can draw through the names. */

const LINE_SOURCE_LABELS = {
  "session.lines": "Your saved lines",
  roster_projection: "Projected lines",
};

const arr = (v) => (Array.isArray(v) ? v : []);
const num = (v, d = null) => (Number.isFinite(Number(v)) ? Number(v) : d);

function unitName(slot, fallback) {
  const raw = String(slot || "").trim();
  const m = raw.match(/^([FD])\s*(\d+)$/i);
  if (!m) return raw || fallback;
  return `${m[1].toUpperCase() === "F" ? "Line" : "Pair"} ${m[2]}`;
}

function tone(score, invert = false) {
  const s = Math.max(0, Math.min(100, Number(score) || 0));
  return chemistryTone(invert ? 100 - s : s) || "low";
}

function Badge({ score, label }) {
  if (score == null) return null;
  return (
    <span className={`chx-badge is-${tone(score)}`}>
      <b>{Math.round(score)}</b>
      <em>{label || chemistryLabel(score)}</em>
    </span>
  );
}

function Bar({ label, value, invert = false, hint = "" }) {
  const v = num(value);
  if (v == null) return null;
  const safe = Math.max(0, Math.min(100, v));
  return (
    <div className={`chx-bar is-${tone(safe, invert)}`} title={hint || undefined}>
      <div className="chx-bar__top">
        <span>{label}</span>
        <b>{Math.round(safe)}</b>
      </div>
      <span className="chx-bar__track"><i style={{ width: `${Math.max(3, safe)}%` }} /></span>
    </div>
  );
}

function Panel({ kicker, title, right = null, className = "", children }) {
  return (
    <section className={`chx-panel ${className}`}>
      <header className="chx-panel__head">
        <div>
          {kicker ? <span className="chx-kicker">{kicker}</span> : null}
          <h3>{title}</h3>
        </div>
        {right}
      </header>
      <div className="chx-panel__body">{children}</div>
    </section>
  );
}

const SCHEME_ROWS = [
  ["position_fit", "Position fit", "Is everyone playing his natural spot?"],
  ["linemate_compatibility", "Game fit", "Do their games fit? Passing, shooting, defence, pace and skill level, read from ratings."],
  ["role_balance", "Role balance", "Does the unit have the mix of roles it needs?"],
  ["coach_system_fit", "Coach system", "How well they suit the coach's system."],
  ["familiarity", "Familiarity", "Games played together. Grows with time on the same unit."],
  ["morale", "Morale", "How happy the players on the unit are."],
  ["usage_satisfaction", "Usage", "Are they happy with the ice time they get?"],
];

/* Mirrors SimEngine engine.chem_edge: symmetric around a typical unit (60). */
function chemEffect(chem) {
  const e = Math.max(-1, Math.min(1, ((Number(chem) || 60) - 60) / 30));
  const pct = (v) => `${v >= 0 ? "+" : "−"}${Math.abs(Math.round(v))}%`;
  return { edge: e, shots: pct(10 * e), against: pct(-7 * e), share: pct(12 * e) };
}

function EffectStrip({ chem }) {
  const fx = chemEffect(chem);
  const t = fx.edge > 0.05 ? "good" : fx.edge < -0.05 ? "bad" : "flat";
  return (
    <div className={`chx-effect is-${t}`} title="What this chemistry does in games. Same numbers the sim uses.">
      <span className="chx-effect__label">On the ice</span>
      <span><b>{fx.shots}</b> shot quality</span>
      <span><b>{fx.against}</b> chances against</span>
      <span><b>{fx.share}</b> share of goals</span>
    </div>
  );
}

function UnitCard({ row, idx, fallback }) {
  const sf = row.scheme_fit || {};
  return (
    <article className={`chx-unit is-${tone(row.chemistry)}`}>
      <header className="chx-unit__head">
        <h4>{unitName(row.slot, `${fallback} ${idx + 1}`)}</h4>
        <Badge score={row.chemistry} label={row.label} />
      </header>
      <div className="chx-players">
        {arr(row.players).length ? arr(row.players).map((p, i) => (
          <span key={`${p.name}-${i}`} className="chx-player">
            {p.position ? <em>{p.position}</em> : null}
            <b>{p.name}</b>
          </span>
        )) : <span className="chx-player is-empty"><b>No players</b></span>}
      </div>
      {row.chemistry != null ? <EffectStrip chem={row.chemistry} /> : null}
      {row.time_together && row.time_together.ceiling != null ? (() => {
        const tt = row.time_together;
        const pct = Math.round((Number(tt.progress) || 0) * 100);
        const form = Number(tt.form) || 0;
        const played = Math.round(Number(tt.played) || 0);
        const trend = played < 1 ? ["Untested", "neutral"] : form >= 0.15 ? ["Building", "up"] : form <= -0.15 ? ["Slipping", "down"] : ["Stalled", "neutral"];
        return (
          <div className="chx-grow" title="Chemistry only grows when the unit plays well together: points, goal differential and shot share. Bad games wear it down.">
            <div className="chx-grow__top">
              <span className="chx-effect__label">Earned on the ice <em className={`chx-trend chx-trend--${trend[1]}`}>{trend[0]}</em></span>
              <b>+{Math.round(tt.gain)} <small>of +{Math.round(tt.ceiling)}</small></b>
            </div>
            <span className="chx-bar__track"><i style={{ width: `${Math.max(3, pct)}%` }} /></span>
            <small>{played} games together · {pct >= 90 ? "fully built" : "grows only when they win their minutes (points, goal diff, shot share)"}</small>
          </div>
        );
      })() : null}
      {row.identity ? <p className="chx-unit__identity">{row.identity}</p> : null}
      {row.risk ? <p className="chx-unit__risk">⚠ {row.risk}</p> : null}
      {arr(row.factors).length || arr(row.concerns).length ? (
        <div className="chx-chips">
          {arr(row.factors).slice(0, 3).map((f, i) => <span key={`f${i}`} className="chx-chip is-good">▲ {f}</span>)}
          {arr(row.concerns).slice(0, 2).map((c, i) => <span key={`c${i}`} className="chx-chip is-bad">▼ {c}</span>)}
        </div>
      ) : null}
      {row.scheme_fit ? (
        <div className="chx-bars">
          {SCHEME_ROWS.map(([key, label, hint]) => <Bar key={key} label={label} value={sf[key]} hint={hint} />)}
        </div>
      ) : null}
    </article>
  );
}

function pulseMeaning(overall) {
  const v = Number(overall) || 50;
  if (v >= 75) return "The room is tight. Players back each other and handle bad stretches well. Keep it that way: avoid needless line juggling.";
  if (v >= 60) return "A healthy room. Small issues won't snowball, and units that play together will keep improving.";
  if (v >= 45) return "A neutral room. It can go either way: a losing streak or an unhappy player could tip it. Stable lines and keeping promises help most.";
  return "A fragile room. Tension is high enough to hurt results. Fix the unhappy players and stop shuffling lines.";
}

export default function ChemistryScreen() {
  const { setScreen, franchiseState } = useGameUI();
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [report, setReport] = useState(null);

  useEffect(() => {
    let alive = true;
    setLoading(true);
    setError("");
    getFranchiseChemistry()
      .then((data) => { if (alive) setReport(data || null); })
      .catch(() => {
        if (alive) {
          setError("Chemistry report unavailable until the franchise room data initializes.");
          setReport(null);
        }
      })
      .finally(() => { if (alive) setLoading(false); });
    return () => { alive = false; };
  }, []);

  const room = report?.room || {};
  const lines = arr(report?.lines);
  const pairs = arr(report?.pairs);
  const goalies = arr(report?.goalies);
  const topConnections = arr(report?.top_connections);
  const concerns = arr(report?.concerns).filter((c) => !/no saved even-strength lines/i.test(String(c)));
  const pressure = arr(report?.storyline_pressure);
  const teamName = report?.team_name || franchiseState?.team?.name || "Team";
  const teamLogo = resolveFranchiseTeamLogo(franchiseState?.team, teamName);
  const projected = report?.line_source && report.line_source !== "session.lines";
  const overall = num(room.overall, 50);

  const roomStats = [
    ["Morale", room.morale, false, "How happy the players are overall."],
    ["Confidence", room.confidence, false, "Belief in their own game. Rises with wins and good minutes."],
    ["Role satisfaction", room.role_satisfaction, false, "Are players happy with their job and ice time?"],
    ["Leadership", room.leadership, false, "Strength of the veteran voices in the room."],
    ["Tension", room.tension, true, "Friction between players. Lower is better."],
    ["Buy-in", room.buy_in, false, "How committed they are to the system."],
    ["Coach trust", room.coach_trust, false, "How much the room believes in the coach."],
    ["Chaos resistance", room.chaos_resistance, false, "How well the room absorbs drama and bad streaks."],
  ];

  const ranked = roomStats
    .filter(([, v]) => num(v) != null)
    .map(([label, v, inv]) => ({ label, eff: inv ? 100 - Number(v) : Number(v), raw: Number(v), inv }));
  const best = [...ranked].sort((a, b) => b.eff - a.eff)[0];
  const worst = [...ranked].sort((a, b) => a.eff - b.eff)[0];

  /* What to do: concrete steps from the report. */
  const todo = useMemo(() => {
    const out = [];
    const units = [
      ...lines.map((r, i) => ({ ...r, name: unitName(r.slot, `Line ${i + 1}`) })),
      ...pairs.map((r, i) => ({ ...r, name: unitName(r.slot, `Pair ${i + 1}`) })),
    ].filter((u) => num(u.chemistry) != null);
    const weakest = [...units].sort((a, b) => a.chemistry - b.chemistry)[0];
    if (weakest && weakest.chemistry < 70) {
      const sf = weakest.scheme_fit || {};
      const low = SCHEME_ROWS.filter(([k]) => num(sf[k]) != null).sort((a, b) => sf[a[0]] - sf[b[0]])[0];
      out.push({
        tone: weakest.chemistry < 45 ? "bad" : "warn",
        text: `${weakest.name} is your weakest unit (${Math.round(weakest.chemistry)}).${low ? ` Its lowest mark is ${low[1].toLowerCase()} (${Math.round(sf[low[0]])}): ${low[2].toLowerCase()}` : ""}`,
        action: "Open lines",
      });
    }
    // Strong pairs that don't play together.
    const unitOf = {};
    units.forEach((u) => arr(u.players).forEach((p) => { unitOf[p.name] = u.name; }));
    const split = topConnections.find((c) => num(c.chemistry, 0) >= 75 && unitOf[c.player_a_name] && unitOf[c.player_b_name] && unitOf[c.player_a_name] !== unitOf[c.player_b_name]);
    if (split) {
      out.push({ tone: "good", text: `${split.player_a_name} and ${split.player_b_name} have ${Math.round(split.chemistry)} chemistry but play on different units (${unitOf[split.player_a_name]} / ${unitOf[split.player_b_name]}). Putting them together is free chemistry.`, action: "Open lines" });
    }
    if (num(room.tension, 0) >= 55) out.push({ tone: "bad", text: `Room tension is ${Math.round(room.tension)}. Talk to unhappy players in Player Meetings and keep lines stable for a week.`, action: "Meetings" });
    if (num(room.role_satisfaction, 100) < 55) out.push({ tone: "warn", text: `Role satisfaction is ${Math.round(room.role_satisfaction)}. Someone thinks he deserves more ice time: check Player Meetings for who.`, action: "Meetings" });
    if (num(room.leadership, 100) < 50) out.push({ tone: "warn", text: `Leadership is only ${Math.round(room.leadership)}. A veteran with high leadership, or naming a captain, steadies the room.` });
    concerns.slice(0, 2).forEach((c) => out.push({ tone: "warn", text: String(c) }));
    if (!out.length) out.push({ tone: "good", text: "Nothing urgent. Every unit is in decent shape and the room is steady. Keep lines together to build familiarity." });
    return out.slice(0, 6);
  }, [lines, pairs, topConnections, room.tension, room.role_satisfaction, room.leadership, concerns]);

  const goTo = (action) => {
    if (action === "Meetings") setScreen(SCREENS.STORYLINES);
    else setScreen(SCREENS.EDIT_LINES);
  };

  return (
    <div className="chx-root">
      <main className="chx-screen">
        <section className="chx-hero">
          <div className="chx-hero__id">
            <button type="button" className="chx-back" onClick={() => setScreen(SCREENS.HUB)}>◀ Hub</button>
            <span className="chx-hero__logo">{teamLogo ? <img src={teamLogo} alt="" /> : null}</span>
            <div>
              <span className="chx-kicker">{teamName} · locker room</span>
              <h1>Room Chemistry</h1>
              <p>{pulseMeaning(overall)}</p>
              <small>
                Updated {report?.as_of_date || "today"}
                {report?.line_source ? ` · ${LINE_SOURCE_LABELS[report.line_source] || "Projected lines"}` : ""}
              </small>
            </div>
          </div>
          <div className="chx-hero__score">
            <span className="chx-kicker">Room pulse</span>
            <strong className={`is-${tone(overall)}`}>{Math.round(overall)}</strong>
            <em>{room.label || chemistryLabel(overall)}</em>
          </div>
          <div className="chx-hero__tiles">
            {best ? <div className="chx-tile is-good"><small>Biggest strength</small><b>{best.label}</b><span>{Math.round(best.raw)}</span></div> : null}
            {worst ? <div className="chx-tile is-bad"><small>Biggest drag</small><b>{worst.label}</b><span>{Math.round(worst.raw)}</span></div> : null}
            <button type="button" className="chx-cta" onClick={() => setScreen(SCREENS.EDIT_LINES)}>Edit lines ▶</button>
            <DeskButton name="pairs" />
          </div>
        </section>

        {!loading && !error && projected ? (
          <div className="chx-banner" role="status">
            <span><b>Projected lines.</b> You haven't saved even-strength lines yet, so these units come from roster order. Save your lines to see chemistry for the lineup you actually dress.</span>
            <button type="button" onClick={() => setScreen(SCREENS.EDIT_LINES)}>Open Line Builder</button>
          </div>
        ) : null}

        {loading ? <div className="chx-empty">Loading chemistry report…</div> : null}
        {!loading && error ? <div className="chx-empty">{error}</div> : null}

        {!loading && !error ? (
          <>
            <div className="chx-row">
              <Panel kicker="Your staff's read" title="What to do" className="chx-todo">
                <ul className="chx-todo__list">
                  {todo.map((t, i) => (
                    <li key={i} className={`is-${t.tone}`}>
                      <span className="chx-todo__mark" aria-hidden>{t.tone === "good" ? "✓" : "!"}</span>
                      <p>{t.text}</p>
                      {t.action ? <button type="button" onClick={() => goTo(t.action)}>{t.action} ▶</button> : null}
                    </li>
                  ))}
                </ul>
              </Panel>
              <Panel kicker="All 8 room stats" title="Room pulse" right={<div className="chx-legend">{CHEMISTRY_BANDS.map((b) => <span key={b.tone} className={`is-${b.tone}`}>{b.label}</span>)}</div>}>
                <div className="chx-pulse">
                  {roomStats.map(([label, value, inv, hint]) => <Bar key={label} label={label} value={value} invert={inv} hint={hint} />)}
                </div>
                <p className="chx-note">Hover a stat for what it means. Tension reads the other way: lower is better.</p>
              </Panel>
            </div>

            <Panel kicker="Even strength" title="Forward lines" right={<span className="chx-hint">Chemistry changes how a unit plays: 60 is typical, 90 is elite (+10% shot quality), 30 is broken (−10%).</span>}>
              <div className="chx-units chx-units--4">
                {lines.length ? lines.map((row, idx) => <UnitCard key={`l${idx}`} row={row} idx={idx} fallback="Line" />) : <div className="chx-empty">No forward lines yet.</div>}
              </div>
            </Panel>

            <Panel kicker="Even strength" title="Defence pairs">
              <div className="chx-units chx-units--3">
                {pairs.length ? pairs.map((row, idx) => <UnitCard key={`p${idx}`} row={row} idx={idx} fallback="Pair" />) : <div className="chx-empty">No defence pairs yet.</div>}
              </div>
            </Panel>

            <div className="chx-row chx-row--3">
              <Panel kicker="The crease" title="Goalie room fit">
                {goalies.length ? (
                  <div className="chx-goalies">
                    {goalies.map((g) => (
                      <div key={g.player_id || g.name} className={`chx-goalie is-${tone(g.chemistry)}`}>
                        <div className="chx-goalie__top"><b>{g.name}</b><Badge score={g.chemistry} label={g.label} /></div>
                        <Bar label="Confidence" value={g.confidence} />
                        <Bar label="Pressure response" value={g.pressure_response} />
                      </div>
                    ))}
                  </div>
                ) : <div className="chx-empty">No goalie room fit data yet.</div>}
              </Panel>
              <Panel kicker="Best pairs in the room" title="Top connections">
                <ul className="chx-links">
                  {topConnections.slice(0, 8).map((c, i) => (
                    <li key={`${c.player_a_id}-${c.player_b_id}-${i}`} className={`is-${tone(c.chemistry)}`}>
                      <span className="chx-links__names"><b>{c.player_a_name}</b><i aria-hidden>⇄</i><b>{c.player_b_name}</b></span>
                      <Badge score={c.chemistry} label={c.label} />
                    </li>
                  ))}
                  {!topConnections.length ? <li className="chx-empty">No standout pairs yet.</li> : null}
                </ul>
              </Panel>
              <Panel kicker="Outside noise" title="Storyline pressure">
                <ul className="chx-pressure">
                  {(pressure.length ? pressure : [{ text: "No active storyline pressure." }]).slice(0, 8).map((p, i) => (
                    <li key={`${p.text}-${i}`}>{p.text}</li>
                  ))}
                </ul>
                {concerns.length ? (
                  <>
                    <span className="chx-kicker chx-gap">Room concerns</span>
                    <div className="chx-chips">
                      {concerns.map((c, i) => <span key={i} className="chx-chip is-bad">⚡ {c}</span>)}
                    </div>
                  </>
                ) : null}
              </Panel>
            </div>
          </>
        ) : null}
      </main>
    </div>
  );
}
