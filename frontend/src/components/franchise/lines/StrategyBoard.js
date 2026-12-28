import React, { useMemo, useState } from "react";
import SystemsPanel from "./SystemsPanel";
import PlayerHeadshot from "../../PlayerHeadshot";
import { COACH_CONTROL, LINE_ROLES, PAIR_ROLES, PLANNING_MINUTES, chemGrade, gradeTone, lineRoleOf as lineRole, pairRoleOf as pairRole, shareLimits, shownShare as shareOf } from "../../../utils/lineDeployment";

const arr = (v) => (Array.isArray(v) ? v : []);
const num = (v, d = null) => (v != null && Number.isFinite(Number(v)) ? Number(v) : d);
const cap = (v) => (v ? String(v).charAt(0).toUpperCase() + String(v).slice(1) : "");

/* Mirrors SimEngine systems/chemistry.py _COACH_SYSTEM_FIT (favoured, penalised). */
const COACH_SYSTEMS = {
  balanced: { label: "Balanced", favored: ["two_way", "playmaker", "sniper", "shutdown", "puck_mover"], penalized: [], pitch: "Plays whoever earns it. No style is punished." },
  defense_first: { label: "Defence first", favored: ["shutdown", "defensive_defenseman", "grinder", "two_way"], penalized: ["offensive_defenseman"], pitch: "Structure, low risk, a conservative kill. Rewards checkers and stay-at-home D." },
  offensive: { label: "Attack", favored: ["sniper", "playmaker", "offensive_defenseman", "power_forward"], penalized: ["grinder"], pitch: "High risk, D join the rush. Rewards skill; grinders lose minutes." },
  young_fast: { label: "Development", favored: ["sniper", "playmaker", "puck_mover", "two_way"], penalized: ["grinder"], pitch: "Trusts youth, pushes pace and growth." },
  players_coach: { label: "Players' coach", favored: ["two_way", "playmaker", "sniper", "shutdown", "puck_mover"], penalized: [], pitch: "Merit-based minutes and a warm room. Morale carries the system." },
};
function coachSystemKey(raw) {
  const k = String(raw || "").toLowerCase().replace(/[\s-]+/g, "_");
  if (!k) return "balanced";
  if (/develop|teacher|young/.test(k)) return "young_fast";
  if (/defen|structure|shutdown|trap/.test(k)) return "defense_first";
  if (/aggress|attack|offen|run/.test(k)) return "offensive";
  if (/player|culture|leader/.test(k)) return "players_coach";
  return "balanced";
}
/* Editor role keys -> backend playstyle keys used by the coach table. */
function playstyleKey(p) {
  // The rating-derived role (what the line cards show) wins over the stored chemistry playstyle tag.
  const raw = String(p?.play_role_label || p?.role_label || p?.archetype || p?.chemistry_profile?.playstyle || p?.playstyle || "").toLowerCase().replace(/[\s-]+/g, "_");
  if (!raw) return "";
  // "Defensive F" is a forward who checks; it used to leak on screen as "Defensive_f".
  if (raw === "defensive_f" || raw.includes("defensive_forward")) return "shutdown";
  if (raw.includes("offensive_d") || raw === "od") return "offensive_defenseman";
  if (raw.includes("defensive_d") || raw === "dd" || raw.includes("shutdown")) return /^(ld|rd|d)$/i.test(p?.position || "") ? "defensive_defenseman" : "shutdown";
  for (const k of ["playmaker", "sniper", "power_forward", "grinder", "enforcer", "puck_mover", "two_way"]) if (raw.includes(k)) return k;
  if (raw.includes("power")) return "power_forward";
  return raw;
}
const STYLE_LABEL = {
  playmaker: "Playmaker", sniper: "Sniper", power_forward: "Power forward", grinder: "Grinder", enforcer: "Enforcer",
  two_way: "Two-way", shutdown: "Shutdown", defensive_defenseman: "Defensive D", offensive_defenseman: "Offensive D", puck_mover: "Puck mover",
};
const SKILL_STYLES = new Set(["playmaker", "sniper", "offensive_defenseman", "puck_mover"]);
const GRIT_STYLES = new Set(["grinder", "enforcer", "power_forward", "shutdown", "defensive_defenseman"]);

function usageOf(line, i) { return line?.usage || (i < 2 ? "attack" : "checking"); }
function pairRoleOf(line, i) { return pairRole(line, i).id; }

/* Why a player fits (or doesn't) his slot and the coach: same terms as the backend formula. */
function playerFit(p, group, line, i, system) {
  const prof = p?.chemistry_profile || {};
  const style = playstyleKey(p);
  const reasons = [];
  let score = num(prof.coach_system_fit);
  const buy = num(prof.defensive_buy_in), coachab = num(prof.coachability), adapt = num(prof.adaptability);
  if (score == null) {
    const base = 0.4 * (buy ?? 50) + 0.32 * (coachab ?? 50) + 0.28 * (adapt ?? 50);
    score = base + (system.favored.includes(style) ? 10 : 0) - (system.penalized.includes(style) ? 7 : 0);
  }
  if (system.favored.includes(style)) reasons.push({ tone: "good", text: `${styleOf(p, style)} suits a ${system.label.toLowerCase()} coach` });
  if (system.penalized.includes(style)) reasons.push({ tone: "bad", text: `${styleOf(p, style)} clashes with a ${system.label.toLowerCase()} coach` });
  if (buy != null && buy >= 68) reasons.push({ tone: "good", text: "works hard on defence" });
  if (buy != null && buy <= 38) reasons.push({ tone: "bad", text: "doesn't commit on defence" });
  if (coachab != null && coachab >= 70) reasons.push({ tone: "good", text: "very coachable" });
  if (coachab != null && coachab <= 35) reasons.push({ tone: "bad", text: "hard to coach" });
  // Deployment fit: does his style match what this unit is asked to do?
  let roleFit = 0;
  if (group === "forwards") {
    const attack = usageOf(line, i) === "attack";
    if (attack && SKILL_STYLES.has(style)) { roleFit = 1; reasons.push({ tone: "good", text: "skill on an attacking line" }); }
    if (attack && (style === "grinder" || style === "enforcer")) { roleFit = -1; reasons.push({ tone: "bad", text: "grinder asked to create offence" }); }
    if (!attack && GRIT_STYLES.has(style)) { roleFit = 1; reasons.push({ tone: "good", text: "built for a checking role" }); }
    if (!attack && style === "sniper") { roleFit = -1; reasons.push({ tone: "bad", text: "sniper buried in a checking role" }); }
  } else if (group === "defense") {
    const r = pairRoleOf(line, i);
    if (r === "shutdown" && (style === "defensive_defenseman" || style === "shutdown")) { roleFit = 1; reasons.push({ tone: "good", text: "true shutdown D" }); }
    if (r === "shutdown" && style === "offensive_defenseman") { roleFit = -1; reasons.push({ tone: "bad", text: "offensive D on the shutdown pair" }); }
    if (r === "offensive" && (style === "offensive_defenseman" || style === "puck_mover")) { roleFit = 1; reasons.push({ tone: "good", text: "moves the puck from the point" }); }
  }
  const total = Math.max(0, Math.min(100, Math.round(score + roleFit * 6)));
  return { score: total, style, reasons: reasons.slice(0, 3) };
}

function findStandingRow(franchiseState) {
  const tid = String(franchiseState?.user_team_id ?? franchiseState?.team?.id ?? "");
  const pools = [franchiseState?.standings, franchiseState?.standings?.rows, franchiseState?.league_standings, franchiseState?.standings_rows];
  for (const pool of pools) {
    const rows = Array.isArray(pool) ? pool : pool && typeof pool === "object" ? Object.values(pool).flat() : [];
    const hit = rows.find((r) => r && String(r.team_id ?? r.id ?? "") === tid);
    if (hit) return hit;
  }
  return null;
}

/* ---- Performance analytics ------------------------------------------------ */
const posGroup = (slot, p) => {
  const k = String(slot || p?.position || "").toUpperCase();
  if (k.startsWith("G")) return "G";
  if (k === "C") return "C";
  if (["LD", "RD", "D"].includes(k)) return "D";
  return "W";
};
/** One number per skater: rating plus what he's actually doing (on-ice xG share, scoring rate).
 *  Small samples lean on the rating. */
function impactOf(p, st, isD) {
  const ovr = num(p?.ovr ?? p?.overall, 70);
  if (!st || !st.gp) return { score: ovr, sample: 0, parts: [] };
  const w = Math.min(1, st.gp / 25);
  const parts = [];
  let adj = 0;
  if (num(st.xgf_pct) != null) { const d = (st.xgf_pct - 50) * 0.35; adj += d; parts.push(["xGF%", st.xgf_pct]); }
  if (num(st.pts60) != null) { const d = (st.pts60 - (isD ? 0.9 : 1.6)) * 3.2; adj += d; parts.push(["P/60", st.pts60]); }
  if (num(st.cf_pct) != null) { adj += (st.cf_pct - 50) * 0.15; parts.push(["CF%", st.cf_pct]); }
  return { score: Math.round((ovr + adj * w) * 10) / 10, sample: st.gp, parts };
}
function pct(v) { return v == null ? "—" : `${Math.round(v)}%`; }
function toneOfPct(v, good = 52, bad = 48) { return v == null ? "" : v >= good ? "is-good" : v < bad ? "is-bad" : ""; }

/** Line suggestions from the numbers: promotions, dressing a better extra, breaking up a unit
 *  that's getting caved. Each one carries a ready lineup the Apply button commits. */
function buildRecommendations(lineState, playerMap, stats, units) {
  const recs = [];
  const fwd = arr(lineState?.forwards), def = arr(lineState?.defense);
  const name = (p) => String(p?.name || "?");
  const last = (p) => name(p).split(" ").slice(-1)[0];
  const at = (group, li) => (group === "defense" ? def : fwd)[li];
  const cell = (group, li, slot) => {
    const id = String(at(group, li)?.slots?.[slot] || "");
    const p = playerMap?.[id];
    return p ? { group, li, slot, id, p, imp: impactOf(p, stats?.[id], group === "defense"), st: stats?.[id] } : null;
  };
  const cells = [];
  fwd.forEach((l, li) => Object.keys(l?.slots || {}).forEach((slot) => { const c = cell("forwards", li, slot); if (c) cells.push(c); }));
  def.forEach((l, li) => Object.keys(l?.slots || {}).forEach((slot) => { const c = cell("defense", li, slot); if (c) cells.push(c); }));
  const dressed = new Set(cells.map((c) => c.id));
  const swap = (a, b) => {
    const next = JSON.parse(JSON.stringify(lineState || {}));
    const la = (a.group === "defense" ? next.defense : next.forwards)[a.li];
    const lb = (b.group === "defense" ? next.defense : next.forwards)[b.li];
    la.slots[a.slot] = b.id;
    lb.slots[b.slot] = a.id;
    return next;
  };
  const put = (a, newId) => {
    const next = JSON.parse(JSON.stringify(lineState || {}));
    (a.group === "defense" ? next.defense : next.forwards)[a.li].slots[a.slot] = newId;
    return next;
  };
  const unitName = (group, li) => `${group === "defense" ? "Pair" : "Line"} ${li + 1}`;
  const evidence = (c) => {
    const st = c.st;
    if (!st?.gp) return `${c.p.ovr} OVR, no games yet`;
    return `${c.p.ovr} OVR · ${st.pts ?? 0} pts in ${st.gp} GP${st.pts60 != null ? ` (${st.pts60}/60)` : ""}${st.xgf_pct != null ? ` · ${Math.round(st.xgf_pct)}% of the chances` : ""}`;
  };
  // 1) Promotions: a lower-line player clearly outplaying an upper-line player at the same position.
  const used = new Set();
  for (const group of ["forwards", "defense"]) {
    const list = cells.filter((c) => c.group === group);
    const ups = [];
    for (const lo of list) {
      for (const hi of list) {
        if (hi.li >= lo.li || posGroup(hi.slot) !== posGroup(lo.slot)) continue;
        const gap = lo.imp.score - hi.imp.score;
        if (gap >= 3.5 && lo.imp.sample >= 6) ups.push({ lo, hi, gap });
      }
    }
    ups.sort((a, b) => b.gap - a.gap);
    for (const u of ups) {
      if (used.has(u.lo.id) || used.has(u.hi.id) || recs.length >= 6) continue;
      used.add(u.lo.id); used.add(u.hi.id);
      recs.push({
        key: `up-${u.lo.id}-${u.hi.id}`, tone: "good", kind: "Promotion",
        title: `Move ${last(u.lo.p)} up to ${unitName(group, u.hi.li)}, ${last(u.hi.p)} down to ${unitName(group, u.lo.li)}`,
        detail: `${name(u.lo.p)}: ${evidence(u.lo)}. ${name(u.hi.p)}: ${evidence(u.hi)}. `,
        players: [u.lo.p, u.hi.p], next: swap(u.lo, u.hi),
      });
    }
  }
  // 2) A healthy extra who's better than the weakest dressed player at his position.
  const extras = Object.values(playerMap || {}).filter((p) => p && !dressed.has(String(p.id)) && p.availability?.placeable !== false && !String(p.position || "").toUpperCase().startsWith("G"));
  for (const group of ["forwards", "defense"]) {
    const isD = group === "defense";
    const pool = extras.filter((p) => (["LD", "RD", "D"].includes(String(p.position).toUpperCase())) === isD)
      .map((p) => ({ p, imp: impactOf(p, stats?.[String(p.id)], isD) })).sort((a, b) => b.imp.score - a.imp.score);
    const weakest = cells.filter((c) => c.group === group && !used.has(c.id)).sort((a, b) => a.imp.score - b.imp.score)[0];
    const best = pool[0];
    if (best && weakest && best.imp.score - weakest.imp.score >= 3 && recs.length < 7) {
      used.add(weakest.id);
      recs.push({
        key: `dress-${best.p.id}-${weakest.id}`, tone: "good", kind: "Lineup",
        title: `Dress ${last(best.p)} instead of ${last(weakest.p)} (${unitName(group, weakest.li)})`,
        detail: `${name(best.p)} (${best.p.ovr} OVR${stats?.[best.p.id]?.gp ? `, ${stats[best.p.id].pts ?? 0} pts in ${stats[best.p.id].gp} GP` : ""}) grades ahead of ${name(weakest.p)}: ${evidence(weakest)}.`,
        players: [best.p, weakest.p], next: put(weakest, String(best.p.id)),
      });
    }
  }
  // 3) Units getting caved in a real sample: swap out the weakest piece for the best piece a line below.
  for (const u of units) {
    const r = u.results;
    if (!r || (r.gp ?? 0) < 8 || num(r.xgf_pct) == null || r.xgf_pct >= 45 || recs.length >= 8) continue;
    const mine = cells.filter((c) => c.group === u.group && c.li === u.i && !used.has(c.id)).sort((a, b) => a.imp.score - b.imp.score)[0];
    const below = cells.filter((c) => c.group === u.group && c.li > u.i && !used.has(c.id) && mine && posGroup(c.slot) === posGroup(mine.slot)).sort((a, b) => b.imp.score - a.imp.score)[0];
    if (mine && below && below.imp.score > mine.imp.score) {
      used.add(mine.id); used.add(below.id);
      recs.push({
        key: `fix-${u.group}-${u.i}`, tone: "bad", kind: "Struggling unit",
        title: `${unitName(u.group, u.i)} is getting outplayed (${Math.round(r.xgf_pct)}% of the chances, ${r.gf}–${r.ga}). Swap ${last(mine.p)} for ${last(below.p)}`,
        detail: `${name(mine.p)}: ${evidence(mine)}. ${name(below.p)}: ${evidence(below)}.`,
        players: [below.p, mine.p], next: swap(mine, below),
      });
    } else if (!recs.some((x) => x.key === `warn-${u.group}-${u.i}`)) {
      recs.push({ key: `warn-${u.group}-${u.i}`, tone: "bad", kind: "Struggling unit",
        title: `${unitName(u.group, u.i)} is losing its minutes: ${Math.round(r.xgf_pct)}% of the chances over ${r.gp} games (${r.gf}–${r.ga})`,
        detail: `No clear upgrade from the units below. Try giving it a ${u.group === "defense" ? "Sheltered" : "Checking"} job in Deployment.`, players: [] });
    }
  }
  // 4) Units clicking: keep them together.
  for (const u of units) {
    const r = u.results;
    if (r && (r.gp ?? 0) >= 10 && num(r.xgf_pct) != null && r.xgf_pct >= 57 && recs.length < 9) {
      recs.push({ key: `keep-${u.group}-${u.i}`, tone: "keep", kind: "Keep together",
        title: `${unitName(u.group, u.i)} is driving play: ${Math.round(r.xgf_pct)}% of the chances, ${r.gf}–${r.ga} in ${r.gp} games`,
        detail: "Don't break this one up. Consider giving it more ice time in Deployment.", players: u.fits.map((f) => f.p) });
    }
  }
  return recs;
}

function applyRiskLevel(lineState, level) {
  const v = Math.max(0, Math.min(100, Number(level) || 0));
  const fwd = lineState?.forwards || [];
  const attacking = Math.round((v / 100) * fwd.length);
  const roles = v >= 67 ? ["neutral", "offensive", "offensive"] : v >= 34 ? ["shutdown", "neutral", "sheltered"] : ["shutdown", "shutdown", "neutral"];
  return {
    ...lineState,
    forwards: fwd.map((line, i) => ({ ...line, zone: i < attacking ? "offensive" : "defensive", usage: i < attacking ? "attack" : "checking" })),
    defense: (lineState?.defense || []).map((line, i) => ({ ...line, pair_role: roles[Math.min(i, roles.length - 1)] })),
  };
}

function applySpreadLevel(lineState, level) {
  const v = Math.max(0, Math.min(100, Number(level) || 0));
  const t = v / 100; // 0 = even rotation, 1 = ride the top two lines
  const lerp = (a, b) => a + (b - a) * t;
  const f = [lerp(26, 37), lerp(25, 32), lerp(25, 19), lerp(24, 12)];
  const d = [lerp(34, 43), lerp(33, 34), lerp(33, 23)];
  const setShares = (units, shares) => (units || []).map((line, i) => (i < shares.length ? { ...line, toi_share: Math.round(shares[i]) } : line));
  const fw = setShares(lineState?.forwards, f);
  const df = setShares(lineState?.defense, d);
  const fix = (units) => { const tot = units.reduce((t, l) => t + (Number(l.toi_share) || 0), 0); if (units.length && tot !== 100) { const last = units.length - 1; units[last] = { ...units[last], toi_share: (Number(units[last].toi_share) || 0) + (100 - tot) }; } return units; };
  return { ...lineState, forwards: fix(fw), defense: fix(df) };
}

/* ---- Small shared pieces --------------------------------------------------- */
const lastOf = (p) => String(p?.name || "").split(" ").slice(-1)[0] || "—";
const styleOf = (p, key) => p?.play_role_label || STYLE_LABEL[key] || cap(String(key || "").replace(/_/g, " "));
const unitLabel = (u) => `${u.group === "defense" ? "Pair" : "Line"} ${u.i + 1}`;
const signed = (v) => (v == null ? "—" : `${v > 0 ? "+" : ""}${v}`);
const pctText = (v) => (v == null ? "—" : `${(v > 1 ? v : v * 100).toFixed(1)}%`);

function Grade({ score, projected }) {
  const grade = chemGrade(score);
  return <b className={`stb-grade is-${gradeTone(grade)}`} title={score == null ? "No chemistry read yet" : `Chemistry ${score}${projected ? ", projected from unsaved changes" : ""}`}>{grade}</b>;
}

function Dial({ title, left, right, value, note, onCommit }) {
  const v = Math.max(0, Math.min(100, Math.round(Number(value) || 0)));
  const [draft, setDraft] = useState(null);
  const commit = () => { if (draft != null) { onCommit?.(draft); setDraft(null); } };
  return <div className="stb-control">
    <h3>{title}</h3>
    <input type="range" min={0} max={100} step={1} value={draft == null ? v : draft} aria-label={`${title}: ${left} to ${right}`}
      onChange={(e) => setDraft(Number(e.target.value))} onPointerUp={commit} onKeyUp={commit} onBlur={commit} />
    <div className="stb-ends"><span>{left}</span><span>{right}</span></div>
    <p>{note}</p>
  </div>;
}

/* ---- Deployment: who plays, how much, and doing what ------------------------- */
function DeployPage({ units, identity, system, coachName, synergy, lineState, shareTotals, suggestions, onApplyLines, onCoach, onDeploy, onShareSet }) {
  const [everyone, setEveryone] = useState(false);
  const mode = lineState?.coach_adjustments || "light";
  return <>
    <section className="stb-card">
      <div className="stb-lead">
        <h2>You play: {identity.label}</h2>
        <p>{identity.blurb}</p>
      </div>
      <div className="stb-controls">
        <Dial title="Risk" left="Safe" right="Aggressive" value={identity.riskPct} note="Changes every line's job at once."
          onCommit={(v) => onApplyLines?.(applyRiskLevel(lineState, v), "Deployment style updated.")} />
        <Dial title="Minutes" left="Even" right="Ride the stars" value={identity.depthPct} note="Moves ice time between your top lines and your depth."
          onCommit={(v) => onApplyLines?.(applySpreadLevel(lineState, v), "Ice-time spread updated.")} />
        <div className="stb-control">
          <h3>Coach during games</h3>
          <div className="stb-pick" role="group" aria-label="Coach during games">
            {COACH_CONTROL.map(([id, label]) => <button key={id} type="button" aria-pressed={mode === id} className={mode === id ? "is-on" : ""} onClick={() => onCoach?.(id)}>{label}</button>)}
          </div>
          <p>{COACH_CONTROL.find(([id]) => id === mode)?.[2]}</p>
        </div>
        <div className="stb-control">
          <h3>{coachName}</h3>
          <strong className={synergy.risk === "clash" ? "is-bad" : synergy.risk === "match" ? "is-good" : ""}>{system.label} coach</strong>
          <p>{synergy.risk === "clash" ? "Your plan fights his style. Expect less buy-in." : synergy.risk === "match" ? "Your plan matches his style." : system.pitch}</p>
        </div>
      </div>
    </section>

    {suggestions.length ? <section className="stb-card stb-fixes">
      <h2>Worth fixing</h2>
      <ul>{suggestions.map((s) => <li key={s.key}><p>{s.text}</p>{s.fix ? <button type="button" className="stb-act" onClick={s.run}>{s.fix}</button> : null}</li>)}</ul>
    </section> : null}

    <div className="stb-two">
      {[["forwards", "Forward lines", LINE_ROLES], ["defense", "Defence pairs", PAIR_ROLES]].map(([group, title, roles]) => {
        const rows = units.filter((u) => u.group === group);
        const total = Math.round(shareTotals?.[group] ?? rows.reduce((a, u) => a + u.share, 0));
        const [lo, hi] = shareLimits(group);
        return <div key={group} className="stb-col"><section className="stb-sheet">
          <header><h2>{title}</h2><span className={total === 100 ? "" : "is-bad"}>Ice time adds up to {total}%</span></header>
          {rows.map((u) => {
            const issues = u.fits.map((f) => ({ p: f.p, why: f.fit.reasons.filter((r) => r.tone === "bad").map((r) => r.text) })).filter((x) => x.why.length);
            const shown = everyone ? u.fits.map((f) => ({ p: f.p, why: f.fit.reasons.map((r) => r.text), good: !f.fit.reasons.some((r) => r.tone === "bad") })) : issues;
            return <article key={u.line.id} className="stb-unit">
              <div className="stb-faces">{u.fits.map((f) => <PlayerHeadshot key={f.p.id} player={f.p} size="sm" />)}</div>
              <div className="stb-names"><small>{unitLabel(u)}</small><strong>{u.fits.map((f) => lastOf(f.p)).join(" · ") || "Empty"}</strong></div>
              <label className="stb-job"><small>Job</small>
                <select value={u.role.id} title={u.role.hint} aria-label={`${unitLabel(u)} job`} onChange={(e) => {
                  const r = roles.find((x) => x.id === e.target.value);
                  if (!r) return;
                  onDeploy?.(group, u.line.id, group === "defense" ? { pair_role: r.id } : { zone: r.zone, usage: r.usage });
                }}>{roles.map((r) => <option key={r.id} value={r.id}>{r.label}</option>)}</select>
              </label>
              <div className="stb-time">
                <small>Ice time</small>
                <b>{u.minutes}<i> min</i></b>
                <input type="range" min={lo} max={hi} step={1} value={Math.max(lo, Math.min(hi, Math.round(u.share)))} aria-label={`${unitLabel(u)} ice time`} onChange={(e) => onShareSet?.(group, u.line.id, Number(e.target.value))} />
                <span>{Math.round(u.share)}%</span>
              </div>
              {shown.length ? <ul className="stb-notes">{shown.map((x) => <li key={x.p.id} className={x.good ? "" : "is-bad"}><b>{lastOf(x.p)}</b> {x.why.join(", ") || "no strong read either way"}</li>)}</ul> : null}
            </article>;
          })}
        </section>
        {group === "defense" ? <div className="stb-foot">
          <button type="button" className="stb-act" aria-pressed={everyone} onClick={() => setEveryone((v) => !v)}>{everyone ? "Only show problems" : "Show how every player fits"}</button>
          <span>Minutes assume 50 at even strength. Press Save lines to keep your changes.</span>
        </div> : null}</div>;
      })}
    </div>
  </>;
}

/* ---- Performance: is it working? --------------------------------------------- */
function PerfPage({ units, getUnitResults, playerMap, stats, lineState, record, gp, gf, ga, room, hubTeam, onApplyLines }) {
  const [applied, setApplied] = useState("");
  const [openUnit, setOpenUnit] = useState("");
  const withResults = useMemo(() => units.map((u) => ({
    ...u,
    results: getUnitResults?.(u.group, Object.values(u.line.slots || {}).map((id) => playerMap[id])) || null,
  })), [units, getUnitResults, playerMap]);
  const recs = useMemo(() => (gp ? buildRecommendations(lineState, playerMap, stats, withResults) : []), [gp, lineState, playerMap, stats, withResults]);
  const team = useMemo(() => {
    let w = 0, xg = 0, cf = 0, wc = 0;
    for (const u of units) for (const f of u.fits) {
      const st = stats[String(f.p.id)];
      if (!st?.gp) continue;
      const tw = num(st.toi_pg, 15) * st.gp;
      if (num(st.xgf_pct) != null) { xg += st.xgf_pct * tw; w += tw; }
      if (num(st.cf_pct) != null) { cf += st.cf_pct * tw; wc += tw; }
    }
    return { xgf: w ? xg / w : null, cf: wc ? cf / wc : null };
  }, [units, stats]);
  const diff = gf != null && ga != null ? gf - ga : null;
  const verdict = !gp ? "" : diff == null || team.xgf == null ? "Results so far" : team.xgf >= 52 && diff > 0 ? "It's working" : team.xgf >= 52 ? "Playing well, not getting results yet" : team.xgf < 48 && diff > 0 ? "Winning, but getting outplayed" : team.xgf < 48 ? "It's not working" : "Breaking even";
  const tension = num(room.tension);
  const facts = [
    ["Record", `${record.w ?? 0}-${record.l ?? 0}-${record.otl ?? 0}`],
    ["Goals for", gf ?? "—"], ["Goals against", ga ?? "—"],
    ["Power play", pctText(num(hubTeam.pp_pct))], ["Penalty kill", pctText(num(hubTeam.pk_pct))],
    ["Shot share", pct(team.cf), toneOfPct(team.cf), "CF%: your share of shot attempts at even strength. Over 50% is winning."],
    ["Chance share", pct(team.xgf), toneOfPct(team.xgf), "xGF%: your share of good chances at even strength. Over 50% is winning."],
    ["Locker room", tension == null ? "—" : tension >= 55 ? "Tense" : tension < 30 ? "Calm" : "Steady", tension == null ? "" : tension >= 55 ? "is-bad" : tension < 30 ? "is-good" : ""],
  ];
  const read = (u) => {
    const txt = (r) => (typeof r === "string" ? r : r?.text || r?.label || "");
    const bad = arr(u.chem?.concerns).map(txt).filter(Boolean)[0];
    const good = arr(u.chem?.factors).map(txt).filter(Boolean)[0];
    return bad ? { text: bad, tone: "is-bad" } : good ? { text: good, tone: "is-good" } : { text: "Nothing stands out yet.", tone: "" };
  };
  return <>
    <section className="stb-card">
      {gp ? <>
        <div className="stb-lead"><h2>{verdict}</h2><p>After {gp} game{gp === 1 ? "" : "s"}.</p></div>
        <dl className="stb-facts">{facts.map(([label, value, tone, hint]) => <div key={label} className={tone || ""} title={hint || undefined}><dt>{label}</dt><dd>{value}</dd></div>)}</dl>
      </> : <div className="stb-lead"><h2>No games yet</h2><p>Your record, line results and staff advice start after opening night. Until then, this is how well each unit should click.</p></div>}
    </section>

    {gp ? <section className="stb-card stb-fixes">
      <h2>What the staff would change</h2>
      {recs.length ? <ul>{recs.map((r) => <li key={r.key} className={`is-${r.tone}`}>
        <span className="stb-faces">{arr(r.players).slice(0, 2).map((p) => <PlayerHeadshot key={p.id} player={p} size="sm" />)}</span>
        <p><strong>{r.title}</strong>{r.detail}</p>
        {r.next ? <button type="button" className="stb-act" disabled={applied === r.key} onClick={() => { onApplyLines?.(r.next, r.title); setApplied(r.key); }}>{applied === r.key ? "Done" : "Make the change"}</button> : null}
      </li>)}</ul> : <p>Nothing. No unit is clearly losing its minutes.</p>}
    </section> : null}

    {[["forwards", "Forward lines"], ["defense", "Defence pairs"]].map(([group, title]) => <section key={group} className="stb-sheet">
      <table className={`stb-table${gp ? "" : " is-early"}`}>
        <thead><tr><th>{title}</th><th className="is-num">Chemistry</th>{gp ? <><th className="is-num">Games together</th><th className="is-num">Goals</th><th className="is-num">Shot share</th><th className="is-num">Chance share</th></> : null}<th>What stands out</th><th /></tr></thead>
        <tbody>{withResults.filter((u) => u.group === group).map((u) => {
          const r = u.results;
          const key = `${u.group}-${u.line.id}`;
          const note = read(u);
          const gd = r?.gp ? (r.gf ?? 0) - (r.ga ?? 0) : null;
          return <React.Fragment key={key}>
            <tr>
              <th scope="row"><div className="stb-who"><span className="stb-faces">{u.fits.map((f) => <PlayerHeadshot key={f.p.id} player={f.p} size="sm" />)}</span><span className="stb-names"><small>{unitLabel(u)} · {u.role.label}</small><strong>{u.fits.map((f) => lastOf(f.p)).join(" · ") || "Empty"}</strong></span></div></th>
              <td className="is-num"><Grade score={num(u.chem?.score)} projected={u.chem?.projected} /></td>
              {gp ? <>
                <td className="is-num" data-l="Games together">{r?.gp ?? 0}</td>
                <td className={`is-num ${gd == null ? "" : gd > 0 ? "is-good" : gd < 0 ? "is-bad" : ""}`} data-l="Goals">{r?.gp ? `${r.gf}–${r.ga}` : "—"}</td>
                <td className={`is-num ${toneOfPct(num(r?.sf_pct))}`} data-l="Shot share">{pct(num(r?.sf_pct))}</td>
                <td className={`is-num ${toneOfPct(num(r?.xgf_pct))}`} data-l="Chance share">{pct(num(r?.xgf_pct))}</td>
              </> : null}
              <td className={`stb-read ${note.tone}`}>{note.text}</td>
              <td><button type="button" className="stb-act" aria-expanded={openUnit === key} onClick={() => setOpenUnit(openUnit === key ? "" : key)}>{openUnit === key ? "Hide" : "Players"}</button></td>
            </tr>
            {openUnit === key ? <tr className="stb-open"><td colSpan={gp ? 8 : 4}>
              <table className="stb-table is-inner">
                <thead><tr><th>Player</th><th>Type</th><th className="is-num">OVR</th><th className="is-num">GP</th><th className="is-num">G-A-PTS</th><th className="is-num">+/-</th><th className="is-num">Ice time</th><th className="is-num">Chance share</th><th>In this job</th></tr></thead>
                <tbody>{u.fits.map((f) => {
                  const st = stats[String(f.p.id)];
                  const why = f.fit.reasons[0];
                  return <tr key={f.p.id}>
                    <th scope="row"><small>{f.slot}</small> {f.p.name}</th>
                    <td>{styleOf(f.p, f.fit.style)}</td>
                    <td className="is-num" data-l="OVR">{Math.round(num(f.p.ovr ?? f.p.overall, 0)) || "—"}</td>
                    <td className="is-num" data-l="GP">{st?.gp ?? 0}</td>
                    <td className="is-num" data-l="G-A-PTS">{st?.gp ? `${st.g ?? 0}-${st.a ?? 0}-${st.pts ?? 0}` : "—"}</td>
                    <td className="is-num" data-l="+/-">{st?.gp ? signed(st.pm ?? 0) : "—"}</td>
                    <td className="is-num" data-l="Ice time">{st?.toi_pg ?? "—"}</td>
                    <td className={`is-num ${toneOfPct(num(st?.xgf_pct))}`} data-l="Chance share">{pct(num(st?.xgf_pct))}</td>
                    <td className={`stb-read ${why ? (why.tone === "bad" ? "is-bad" : "is-good") : ""}`}>{why ? why.text : "No strong read"}</td>
                  </tr>;
                })}</tbody>
              </table>
            </td></tr> : null}
          </React.Fragment>;
        })}</tbody>
      </table>
    </section>)}
  </>;
}

/**
 * Strategy pages of the Lines screen: Systems, Deployment, Performance. The purple bar on top is the
 * only navigation; each page takes the full screen and starts with the controls. Styling: game.css, ".stb-".
 */
export default function StrategyBoard({ tab, onJump, franchiseState, lineState, playerMap, chemistryByUnit, chemReport, onDeploy, onShareSet, onCoach, shareTotals, onApplyLines, getUnitResults, playerStats, hubTeam }) {
  const coachName = franchiseState?.team?.coach || franchiseState?.head_coach_name || "Your coach";
  const archetype = franchiseState?.team?.coach_archetype || franchiseState?.coach_archetype || "balanced";
  const sysKey = coachSystemKey(archetype);
  const system = COACH_SYSTEMS[sysKey];
  const fwd = arr(lineState?.forwards);
  const def = arr(lineState?.defense);

  const units = useMemo(() => {
    const rows = [];
    for (const [group, list] of [["forwards", fwd], ["defense", def]]) {
      list.forEach((line, i) => {
        const players = Object.entries(line?.slots || {}).map(([slot, id]) => ({ slot, p: playerMap?.[String(id || "")] })).filter((x) => x.p);
        const share = shareOf(line, i, group);
        const fits = players.map(({ slot, p }) => ({ slot, p, fit: playerFit(p, group, line, i, system) }));
        rows.push({
          group, line, i, share, fits, chem: chemistryByUnit?.[`${group}:${line.id}`] || null,
          role: group === "defense" ? pairRole(line, i) : lineRole(line, i),
          minutes: (share / 100 * PLANNING_MINUTES.EV).toFixed(1),
        });
      });
    }
    return rows;
  }, [fwd, def, playerMap, chemistryByUnit, system]);

  /* Identity: TOI-weighted style mix, risk, age and depth. */
  const identity = useMemo(() => {
    let w = 0, skill = 0, grit = 0, attackW = 0, ageSum = 0, ageW = 0;
    const styleMinutes = {};
    for (const u of units) {
      const wt = u.share / (u.group === "defense" ? 100 : 100);
      if (u.group === "forwards" && usageOf(u.line, u.i) === "attack") attackW += u.share;
      if (u.group === "defense" && ["offensive", "neutral"].includes(pairRoleOf(u.line, u.i))) attackW += u.share * (pairRoleOf(u.line, u.i) === "offensive" ? 1 : 0.5);
      for (const f of u.fits) {
        w += wt;
        if (SKILL_STYLES.has(f.fit.style)) skill += wt;
        if (GRIT_STYLES.has(f.fit.style)) grit += wt;
        styleMinutes[f.fit.style] = (styleMinutes[f.fit.style] || 0) + wt;
        const age = num(f.p.age);
        if (age) { ageSum += age * wt; ageW += wt; }
      }
    }
    const skillPct = w ? (skill / (skill + grit || 1)) * 100 : 50;
    const riskPct = attackW / 2; // forwards attack share (0-100) + D activation (0-100) averaged
    const topShare = fwd.length ? shareOf(fwd[0], 0, "forwards") + (fwd[1] ? shareOf(fwd[1], 1, "forwards") : 0) : 61;
    const depthPct = Math.max(0, Math.min(100, ((topShare - 50) / 25) * 100));
    const avgAge = ageW ? ageSum / ageW : null;
    const topStyle = Object.entries(styleMinutes).filter(([k]) => k).sort((a, b) => b[1] - a[1])[0]?.[0] || "";
    let label = "Balanced";
    let blurb = "No single trait dominates. You can win any type of game but rarely overwhelm anyone.";
    if (riskPct >= 62 && skillPct >= 58) { label = "Run and gun"; blurb = "Skill-heavy lineup with licence to attack. Expect goals at both ends."; }
    else if (riskPct <= 40 && skillPct <= 45) { label = "Heavy and structured"; blurb = "A checking identity: you grind teams down, win walls and live on low-event games."; }
    else if (riskPct >= 58) { label = "Pressure attack"; blurb = "You push the play even without elite skill. Forecheck and volume shooting."; }
    else if (riskPct <= 42) { label = "Defence first"; blurb = "Safe starts and shutdown matchups. Goals will be hard to come by for both sides."; }
    else if (skillPct >= 62) { label = "Puck possession"; blurb = "Skill and patience: control the puck, cycle and wait for the opening."; }
    if (depthPct >= 75) blurb += " The top six carry most of the minutes, so their health is everything.";
    else if (depthPct <= 20) blurb += " Minutes are spread evenly; depth is the edge.";
    return { label, blurb, skillPct, riskPct, depthPct, avgAge, topStyle };
  }, [units, fwd]);

  /* Coaching synergy: how well the roster's minutes fit the coach's system. */
  const synergy = useMemo(() => {
    const all = units.flatMap((u) => u.fits.map((f) => ({ ...f, share: u.share })));
    const weighted = all.length ? all.reduce((a, f) => a + f.fit.score * f.share, 0) / all.reduce((a, f) => a + f.share, 0) : null;
    const favoured = all.filter((f) => system.favored.includes(f.fit.style)).length;
    const clashes = all.filter((f) => system.penalized.includes(f.fit.style));
    let risk = "neutral";
    if (sysKey === "defense_first" && identity.riskPct >= 60) risk = "clash";
    if (sysKey === "offensive" && identity.riskPct <= 40) risk = "clash";
    if ((sysKey === "defense_first" && identity.riskPct <= 45) || (sysKey === "offensive" && identity.riskPct >= 55)) risk = "match";
    return { score: weighted == null ? null : Math.round(weighted), favoured, clashes, total: all.length, risk };
  }, [units, system, sysKey, identity.riskPct]);

  const record = franchiseState?.team?.record || {};
  const standing = findStandingRow(franchiseState);
  const gf = num(standing?.gf ?? standing?.goals_for), ga = num(standing?.ga ?? standing?.goals_against);
  const gp = num(record.gp ?? standing?.gp, 0);
  const room = chemReport?.room || {};

  const suggestions = useMemo(() => {
    const out = [];
    for (const u of units) {
      const name = unitLabel(u);
      if (u.group === "forwards") {
        const skillN = u.fits.filter((f) => SKILL_STYLES.has(f.fit.style)).length;
        const gritN = u.fits.filter((f) => GRIT_STYLES.has(f.fit.style)).length;
        if (usageOf(u.line, u.i) === "checking" && skillN >= 2) out.push({ key: `use-${u.line.id}`, text: `${name} has ${skillN} skill players doing a ${u.role.label.toLowerCase()} job.`, fix: "Make it Scoring", run: () => onDeploy?.("forwards", u.line.id, { usage: "attack", zone: "offensive" }) });
        if (usageOf(u.line, u.i) === "attack" && gritN >= 2 && u.i >= 2) out.push({ key: `use-${u.line.id}`, text: `${name} is built to check but told to attack.`, fix: "Make it Checking", run: () => onDeploy?.("forwards", u.line.id, { usage: "checking", zone: "defensive" }) });
      }
      const score = num(u.chem?.score);
      if (score != null && score < 45 && u.share >= 25) out.push({ key: `chem-${u.line.id}`, text: `${name} plays ${Math.round(u.share)}% of the night, but its players don't click (${chemGrade(score)}).` });
    }
    if (num(room.tension) != null && room.tension >= 55) out.push({ key: "room", text: "The room is tense. Keeping lines together helps more than changing them." });
    return out.slice(0, 5);
  }, [units, room.tension, onDeploy]);

  return <section className="stb" aria-label={`Strategy: ${tab}`}>
    {tab === "systems" ? <SystemsPanel onJump={onJump} specialTeams={franchiseState?.lines} /> : null}
    {tab === "deploy" ? <DeployPage units={units} identity={identity} system={system} coachName={coachName} synergy={synergy} lineState={lineState}
      shareTotals={shareTotals} suggestions={suggestions} onApplyLines={onApplyLines} onCoach={onCoach} onDeploy={onDeploy} onShareSet={onShareSet} /> : null}
    {tab === "perf" ? <PerfPage units={units} getUnitResults={getUnitResults} playerMap={playerMap} stats={playerStats || {}} lineState={lineState}
      record={record} gp={gp} gf={gf} ga={ga} room={room} hubTeam={hubTeam || {}} onApplyLines={onApplyLines} /> : null}
  </section>;
}
