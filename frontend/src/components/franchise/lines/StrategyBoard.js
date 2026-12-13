import React, { useEffect, useMemo, useState } from "react";
import SystemsPanel from "./SystemsPanel";
import PlayerHeadshot from "../../PlayerHeadshot";
import { PLANNING_MINUTES, shownShare as shareOf } from "../../../utils/lineDeployment";

/* Strategy and results use the same lineup state as the editor below. */

const arr = (v) => (Array.isArray(v) ? v : []);
const num = (v, d = null) => (v != null && Number.isFinite(Number(v)) ? Number(v) : d);
const cap = (v) => (v ? String(v).charAt(0).toUpperCase() + String(v).slice(1) : "");
const avg = (xs) => { const ok = xs.filter((x) => Number.isFinite(x)); return ok.length ? ok.reduce((a, b) => a + b, 0) / ok.length : null; };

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

function zoneOf(line, i) { return line?.zone || (i < 2 ? "offensive" : "defensive"); }
function usageOf(line, i) { return line?.usage || (i < 2 ? "attack" : "checking"); }
function pairRoleOf(line, i) { return line?.pair_role || (i === 0 ? "shutdown" : i === 1 ? "neutral" : "sheltered"); }

function unitRole(group, line, i) {
  if (group === "defense") {
    return {
      shutdown: ["Shutdown pair", "Draws the other team's top line. Needs reads, reach and buy-in more than points."],
      neutral: ["Second pair", "Fair matchups. Expected to break even and move the puck cleanly."],
      offensive: ["Offensive pair", "Gets offensive-zone draws and activates. Wants a puck-mover and a shot from the point."],
      sheltered: ["Sheltered pair", "Easy minutes against depth lines. Good place to grow a young D or hide a weak one."],
    }[pairRoleOf(line, i)] || ["Pair", ""];
  }
  const z = zoneOf(line, i); const u = usageOf(line, i);
  if (z === "offensive" && u === "attack") return [i === 0 ? "Top line" : "Scoring line", "Offensive-zone starts and licence to attack. Lives on finish and playmaking."];
  if (z === "defensive" && u === "checking") return [i >= 3 ? "Energy line" : "Checking line", "Defensive-zone draws, chip-and-chase, hard matchups. Needs grit and buy-in."];
  if (z === "defensive") return ["Transition line", "Starts in its own end but pushes the pace up ice. Needs skaters who can exit and carry."];
  return ["Two-way line", "Offensive-zone starts but plays it safe. A good home for responsible veterans."];
}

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
  if (system.favored.includes(style)) reasons.push({ tone: "good", text: `${STYLE_LABEL[style] || cap(style)} suits a ${system.label.toLowerCase()} coach` });
  if (system.penalized.includes(style)) reasons.push({ tone: "bad", text: `${STYLE_LABEL[style] || cap(style)} clashes with a ${system.label.toLowerCase()} coach` });
  if (buy != null && buy >= 68) reasons.push({ tone: "good", text: `buys in defensively (${buy})` });
  if (buy != null && buy <= 38) reasons.push({ tone: "bad", text: `cheats on defence (${buy} buy-in)` });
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
function fitTone(score) { return score >= 70 ? "good" : score >= 52 ? "mid" : "bad"; }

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
  const unitName = (group, li) => at(group, li)?.name || `${group === "defense" ? "Pair" : "Line"} ${li + 1}`;
  const evidence = (c) => {
    const st = c.st;
    if (!st?.gp) return `${c.p.ovr} OVR, no games yet`;
    return `${c.p.ovr} OVR · ${st.pts ?? 0} pts in ${st.gp} GP${st.pts60 != null ? ` (${st.pts60}/60)` : ""}${st.xgf_pct != null ? ` · ${Math.round(st.xgf_pct)}% xGF` : ""}`;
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
        detail: `${name(u.lo.p)}: ${evidence(u.lo)}. ${name(u.hi.p)}: ${evidence(u.hi)}. Impact ${u.lo.imp.score.toFixed(0)} vs ${u.hi.imp.score.toFixed(0)}.`,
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
        title: `${unitName(u.group, u.i)} is getting outplayed (${Math.round(r.xgf_pct)}% xGF, ${r.gf}–${r.ga}). Swap ${last(mine.p)} for ${last(below.p)}`,
        detail: `${name(mine.p)}: ${evidence(mine)}. ${name(below.p)}: ${evidence(below)}.`,
        players: [below.p, mine.p], next: swap(mine, below),
      });
    } else if (!recs.some((x) => x.key === `warn-${u.group}-${u.i}`)) {
      recs.push({ key: `warn-${u.group}-${u.i}`, tone: "bad", kind: "Struggling unit",
        title: `${unitName(u.group, u.i)} is losing its minutes: ${Math.round(r.xgf_pct)}% xGF over ${r.gp} GP (${r.gf}–${r.ga})`,
        detail: "No clear upgrade from the lines below. Try defensive zone starts or a checking role in Deployment.", players: [] });
    }
  }
  // 4) Units clicking: keep them together.
  for (const u of units) {
    const r = u.results;
    if (r && (r.gp ?? 0) >= 10 && num(r.xgf_pct) != null && r.xgf_pct >= 57 && recs.length < 9) {
      recs.push({ key: `keep-${u.group}-${u.i}`, tone: "keep", kind: "Keep together",
        title: `${unitName(u.group, u.i)} is driving play: ${Math.round(r.xgf_pct)}% xGF, ${r.gf}–${r.ga} in ${r.gp} GP`,
        detail: "Don't break this one up. Consider giving it more ice time in Deployment.", players: u.fits.map((f) => f.p) });
    }
  }
  return recs;
}

function DialSlider({ left, right, value, note, onCommit }) {
  const v = Math.max(0, Math.min(100, Math.round(Number(value) || 0)));
  const [draft, setDraft] = useState(null);
  const shown = draft == null ? v : draft;
  return <div className="sbd-meter sbd-meter--live">
    <div className="sbd-meter__ends"><span>{left}</span><span>{right}</span></div>
    <input
      type="range" min={0} max={100} step={1} value={shown}
      className="sbd-dial-range"
      aria-label={`${left} to ${right}`}
      onChange={(e) => setDraft(Number(e.target.value))}
      onPointerUp={() => { if (draft != null) { onCommit?.(draft); setDraft(null); } }}
      onKeyUp={() => { if (draft != null) { onCommit?.(draft); setDraft(null); } }}
      onBlur={() => { if (draft != null) { onCommit?.(draft); setDraft(null); } }}
    />
    {note ? <p className="sbd-meter__note">{note}</p> : null}
  </div>;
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

function Meter({ left, right, value, note }) {
  const v = Math.max(0, Math.min(100, Math.round(value)));
  return <div className="sbd-meter">
    <div className="sbd-meter__ends"><span>{left}</span><span>{right}</span></div>
    <div className="sbd-meter__track"><i style={{ left: `${v}%` }} /></div>
    {note ? <p className="sbd-meter__note">{note}</p> : null}
  </div>;
}
function Choice({ value, options, onPick }) {
  return <div className="ccx-choice" role="radiogroup">
    {options.map(([id, label, hint]) => (
      <button key={id} type="button" role="radio" aria-checked={value === id} className={`ccx-choice__opt ${value === id ? "is-on" : ""}`} onClick={() => onPick(id)} title={hint || label}>
        <b>{label}</b>{hint ? <small>{hint}</small> : null}
      </button>
    ))}
  </div>;
}

const TABS = [["systems", "Systems & identity"], ["deploy", "Deployment"], ["perf", "Performance"]];
const TAB_INFO = {
  deploy: ["Who plays how much", "Split even-strength ice time between your units. Forwards and defence each have to add up to 100%. Use − / + per unit, or the minutes sliders on the lines."],
  perf: ["Is the plan working?", "Results, room chemistry and a report on every unit, from the same model the sim uses."],
  systems: ["How you play without the puck and with it", "Pick your forecheck, defensive coverage, breakout, zone attack, power play and penalty kill. See who fits each, who in the league fits best, and who would click on any of your lines. Systems change the chances you create and allow in every game."],
};

function PerfPanel({ units, getUnitResults, playerMap, stats, lineState, record, gp, gf, ga, room, chemReport, identity, hubTeam, onApplyLines }) {
  const [applied, setApplied] = useState("");
  const withResults = useMemo(() => units.map((u) => ({
    ...u,
    results: getUnitResults?.(u.group, Object.values(u.line.slots || {}).map((id) => playerMap[id])) || null,
  })), [units, getUnitResults, playerMap]);
  const recs = useMemo(() => buildRecommendations(lineState, playerMap, stats, withResults), [lineState, playerMap, stats, withResults]);
  // Team analytics from the dressed skaters (TOI-weighted).
  const team = useMemo(() => {
    let w = 0, xg = 0, cf = 0, wc = 0, fin = 0;
    let best = null, worst = null, pace = null;
    for (const u of units) for (const f of u.fits) {
      const st = stats[String(f.p.id)];
      if (!st?.gp) continue;
      const tw = (num(st.toi_pg, 15)) * st.gp;
      if (num(st.xgf_pct) != null) { xg += st.xgf_pct * tw; w += tw; if (st.gp >= 8) { if (!best || st.xgf_pct > best.v) best = { p: f.p, v: st.xgf_pct }; if (!worst || st.xgf_pct < worst.v) worst = { p: f.p, v: st.xgf_pct }; } }
      if (num(st.cf_pct) != null) { cf += st.cf_pct * tw; wc += tw; }
      if (num(st.g_minus_xg) != null) fin += st.g_minus_xg;
      if (num(st.pts60) != null && st.gp >= 8 && (!pace || st.pts60 > pace.v)) pace = { p: f.p, v: st.pts60 };
    }
    return { xgf: w ? xg / w : null, cf: wc ? cf / wc : null, fin, best, worst, pace };
  }, [units, stats]);
  const last = (p) => String(p?.name || "").split(" ").slice(-1)[0];
  const apply = (r) => { if (!r.next || !onApplyLines) return; onApplyLines(r.next, r.title); setApplied(r.key); };
  const gd = gf != null && ga != null && gp ? (gf - ga) / gp : null;
  const pp = num(hubTeam.pp_pct), pk = num(hubTeam.pk_pct);
  return (
    <div className="sbp">
      <div className="sbp-top">
        <article className="sbp-card">
          <span className="ccx-kicker">Results</span>
          <div className="sbp-kpis">
            <div><small>Record</small><b>{gp ? `${record.w ?? 0}-${record.l ?? 0}-${record.otl ?? 0}` : "—"}</b></div>
            <div><small>Points</small><b>{record.pts ?? "—"}</b></div>
            <div><small>GF / GA</small><b>{gf != null && ga != null ? `${gf} / ${ga}` : "—"}</b></div>
            <div><small>Goal diff / GP</small><b className={gd == null ? "" : gd > 0 ? "is-good" : gd < 0 ? "is-bad" : ""}>{gd == null ? "—" : `${gd > 0 ? "+" : ""}${gd.toFixed(2)}`}</b></div>
            <div><small>Power play</small><b>{pp == null ? "—" : `${(pp > 1 ? pp : pp * 100).toFixed(1)}%`}</b></div>
            <div><small>Penalty kill</small><b>{pk == null ? "—" : `${(pk > 1 ? pk : pk * 100).toFixed(1)}%`}</b></div>
          </div>
          <p className="sbp-note">{gf != null && ga != null && gp ? (gf / gp >= 3.3 && identity.riskPct < 45 ? "You score like an attacking team while deploying safely: there may be more to unlock." : ga / gp >= 3.3 && identity.riskPct >= 55 ? "You are leaking goals with an aggressive setup. Consider defensive starts for the bottom six." : "Results are in line with the identity you've built.") : "Play a few games to see how the plan holds up."}</p>
        </article>
        <article className="sbp-card">
          <span className="ccx-kicker">Even-strength analytics</span>
          <div className="sbp-kpis">
            <div><small>On-ice xGF%</small><b className={toneOfPct(team.xgf)}>{pct(team.xgf)}</b></div>
            <div><small>On-ice CF%</small><b className={toneOfPct(team.cf)}>{pct(team.cf)}</b></div>
            <div><small>Finishing vs xG</small><b className={team.fin > 2 ? "is-good" : team.fin < -2 ? "is-bad" : ""}>{team.fin ? `${team.fin > 0 ? "+" : ""}${team.fin.toFixed(1)}` : "—"}</b></div>
          </div>
          <div className="sbp-leaders">
            {team.best ? <span className="is-good"><PlayerHeadshot player={team.best.p} size="xs" /> Drives play: <b>{last(team.best.p)}</b> {Math.round(team.best.v)}% xGF</span> : null}
            {team.pace ? <span><PlayerHeadshot player={team.pace.p} size="xs" /> Best scoring rate: <b>{last(team.pace.p)}</b> {team.pace.v}/60</span> : null}
            {team.worst && team.worst.v < 47 ? <span className="is-bad"><PlayerHeadshot player={team.worst.p} size="xs" /> Getting caved: <b>{last(team.worst.p)}</b> {Math.round(team.worst.v)}% xGF</span> : null}
          </div>
          <p className="sbp-note">{team.fin > 4 ? "Shooters are finishing well above expected. Some of that usually cools off." : team.fin < -4 ? "Finishing below expected: the chances are there, the goals should come." : "Scoring is close to what the chances say it should be."}</p>
        </article>
        <article className="sbp-card">
          <span className="ccx-kicker">Room</span>
          <div className="sbp-kpis">
            <div><small>Room chemistry</small><b className={num(room.overall) == null ? "" : room.overall >= 65 ? "is-good" : room.overall < 45 ? "is-bad" : ""}>{num(room.overall) != null ? Math.round(room.overall) : "—"}</b></div>
            <div><small>Tension</small><b className={num(room.tension) == null ? "" : room.tension >= 55 ? "is-bad" : room.tension < 30 ? "is-good" : ""}>{num(room.tension) != null ? Math.round(room.tension) : "—"}</b></div>
          </div>
          <p className="sbp-note">{chemReport?.narrative || "The chemistry report loads with the lineup."}</p>
        </article>
      </div>

      <article className="sbp-card sbp-recs">
        <div className="sbp-head"><span className="ccx-kicker">Staff recommendations</span><small>From on-ice xG share, scoring rate, Corsi and ratings. Small samples lean on ratings.</small></div>
        {recs.length ? (
          <div className="sbp-recgrid">
            {recs.map((r) => (
              <div key={r.key} className={`sbp-rec is-${r.tone}`}>
                <div className="sbp-rec__faces">{arr(r.players).slice(0, 3).map((p) => <PlayerHeadshot key={p.id} player={p} size="sm" />)}</div>
                <div className="sbp-rec__copy">
                  <small>{r.kind}</small>
                  <b>{r.title}</b>
                  <p>{r.detail}</p>
                </div>
                {r.next ? (
                  <button type="button" className="ccx-btn ccx-btn--primary ccx-btn--sm" disabled={applied === r.key} onClick={() => apply(r)}>{applied === r.key ? "Applied" : "Apply"}</button>
                ) : null}
              </div>
            ))}
          </div>
        ) : <p className="sbp-note">No changes recommended. Every unit is performing at or above what its players' numbers suggest.</p>}
      </article>

      <article className="sbp-card sbp-units">
        <div className="sbp-head">
          <span className="ccx-kicker">Unit report</span>
          <span className="sbu-legend"><i className="is-good" />Strong <i className="is-mid" />OK <i className="is-bad" />Problem</span>
        </div>
        {[["forwards", "Forward lines"], ["defense", "Defence pairs"]].map(([group, title]) => (
          <div key={group} className="sbu-group">
            <h5 className="sbu-group__title">{title}</h5>
            <div className={`sbu-grid is-${group}`}>
              {withResults.filter((u) => u.group === group).map((u) => {
                const c = u.chem || {};
                const results = u.results;
                const score = num(c.score);
                const tone = score == null ? "mid" : fitTone(score);
                const txt = (r) => (typeof r === "string" ? r : r?.text || r?.label || "");
                const concerns = arr(c.concerns).map(txt).filter(Boolean).slice(0, 2);
                const factors = arr(c.factors).map(txt).filter(Boolean).slice(0, 3);
                const diff = results?.gp ? (results.gf ?? 0) - (results.ga ?? 0) : null;
                const xg = num(results?.xgf_pct);
                const label = u.line.name || `${group === "defense" ? "Pair" : "Line"} ${u.i + 1}`;
                return (
                  <section key={`${u.group}-${u.line.id}`} className={`sbu-card is-${tone}`}>
                    <header className="sbu-card__top">
                      <div className="sbu-card__id"><b>{label}</b><span title={u.roleWhy}>{u.role} · {Math.round(u.share)}% of EV ice</span></div>
                      <div className={`sbu-chem is-${tone}`} title="Modeled chemistry (same model the sim uses)"><b>{score ?? "—"}{c.projected ? "*" : ""}</b><small>Chem</small></div>
                    </header>
                    <ul className="sbu-players">
                      {u.fits.length ? u.fits.map((f) => {
                        const parts = String(f.p.name || "").split(" ");
                        const st = stats[String(f.p.id)];
                        const ovr = num(f.p.ovr ?? f.p.overall);
                        return (
                          <li key={f.p.id} className="sbu-player" title={`${f.p.name} · ${STYLE_LABEL[f.fit.style] || cap(f.fit.style) || "Role unknown"} · fit ${f.fit.score}`}>
                            <PlayerHeadshot player={f.p} size="sm" className="sbu-player__face" />
                            <div className="sbu-player__main">
                              <div className="sbu-player__row1">
                                <span className="sbu-player__slot">{String(f.slot || "").toUpperCase()}</span>
                                <span className="sbu-player__name"><small>{parts.length > 1 ? parts[0] : ""}</small><b>{parts.slice(-1)[0]}</b></span>
                                <em className="sbu-player__style">{STYLE_LABEL[f.fit.style] || cap(f.fit.style)}</em>
                              </div>
                              <div className="sbu-player__row2">
                                {st?.gp ? (
                                  <>
                                    <span>{st.gp} GP</span>
                                    <span><b>{st.g ?? 0}-{st.a ?? 0}-{st.pts ?? 0}</b></span>
                                    <span className={(st.pm ?? 0) > 0 ? "is-good" : (st.pm ?? 0) < 0 ? "is-bad" : ""}>{(st.pm ?? 0) > 0 ? "+" : ""}{st.pm ?? 0}</span>
                                    {st.pts60 != null ? <span>{st.pts60} P/60</span> : null}
                                    {st.xgf_pct != null ? <span className={toneOfPct(st.xgf_pct)}>{Math.round(st.xgf_pct)} xGF%</span> : null}
                                    {st.cf_pct != null ? <span className={toneOfPct(st.cf_pct)}>{Math.round(st.cf_pct)} CF%</span> : null}
                                    {st.toi_pg != null ? <span>{st.toi_pg}m</span> : null}
                                  </>
                                ) : <span className="is-dim">No games this season</span>}
                              </div>
                            </div>
                            {ovr != null ? <span className="sbu-player__ovr">{Math.round(ovr)}</span> : null}
                            <i className={`sbu-player__fit is-${fitTone(f.fit.score)}`} aria-label={`Fit ${f.fit.score}`} />
                          </li>
                        );
                      }) : <li className="sbu-player is-empty">Empty unit</li>}
                    </ul>
                    <div className="sbu-stats">
                      <div><small>Shared GP</small><b>{results?.gp ?? "—"}</b></div>
                      <div><small>GF–GA</small><b className={diff == null ? "" : diff > 0 ? "is-good" : diff < 0 ? "is-bad" : ""}>{results?.gp ? `${results.gf}–${results.ga}` : "—"}</b></div>
                      <div><small>Shots %</small><b className={toneOfPct(num(results?.sf_pct))}>{results?.sf_pct == null ? "—" : Math.round(results.sf_pct)}</b></div>
                      <div className="sbu-xg">
                        <small>xGF%</small>
                        <b className={toneOfPct(xg)}>{xg == null ? "—" : Math.round(xg)}</b>
                        <span className="sbu-xg__bar"><i style={{ width: `${xg == null ? 0 : Math.max(0, Math.min(100, xg))}%` }} /></span>
                      </div>
                    </div>
                    <div className="sbu-read">
                      {concerns.map((t, k) => <p key={`c${k}`} className="is-bad"><i>!</i>{t}</p>)}
                      {factors.map((t, k) => <p key={`f${k}`} className="is-good"><i>+</i>{t}</p>)}
                      {!concerns.length && !factors.length ? <p className="is-dim">{results?.gp ? "Nothing stands out yet." : "Hasn't played together yet."}</p> : null}
                    </div>
                  </section>
                );
              })}
            </div>
          </div>
        ))}
        <p className="sbp-note">* projected from unsaved changes. Shared results are recorded for this exact unit at even strength this season.</p>
      </article>
    </div>
  );
}

export default function StrategyBoard({ openTab, onOpenTab, onJump, franchiseState, lineState, playerMap, chemistryByUnit, chemReport, onDeploy, onShareSet, onCoach, shareTotals, onApplyLines, getUnitResults, playerStats, hubTeam }) {
  // Controlled by the Lines top bar: the open section is a single piece of state there, so
  // Systems / Deployment / Performance / PP / PK / Goalies are each one click from anywhere.
  const controlled = typeof onOpenTab === "function";
  const [localTab, setLocalTab] = useState("systems");
  const [localOpen, setLocalOpen] = useState(false);
  const open = controlled ? Boolean(openTab) : localOpen;
  const tab = controlled ? (openTab || "systems") : localTab;
  const setOpen = (v) => { const next = typeof v === "function" ? v(open) : v; if (controlled) onOpenTab(next ? tab : ""); else setLocalOpen(next); };
  const pickTab = (id) => {
    const same = open && id === tab;
    if (controlled) onOpenTab(same ? "" : id);
    else { setLocalTab(id); setLocalOpen(!same); }
  };
  const toggle = () => setOpen(!open);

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
        const chem = chemistryByUnit?.[`${group}:${line.id}`] || null;
        const fits = players.map(({ slot, p }) => ({ slot, p, fit: playerFit(p, group, line, i, system) }));
        const [role, roleWhy] = unitRole(group, line, i);
        rows.push({ group, line, i, share, chem, fits, role, roleWhy, minutes: (share / 100 * PLANNING_MINUTES.EV).toFixed(1), fitAvg: avg(fits.map((f) => f.fit.score)) });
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

  /* Adjustments: concrete suggestions with a one-click fix where we can make one. */
  const suggestions = useMemo(() => {
    const out = [];
    for (const u of units) {
      for (const f of u.fits) {
        if (f.fit.score < 45) out.push({ key: `fit-${f.p.id}`, tone: "bad", text: `${f.p.name} (${STYLE_LABEL[f.fit.style] || "role?"}) is a poor fit on ${u.line.name || `${u.group === "defense" ? "Pair" : "Line"} ${u.i + 1}`}: ${f.fit.reasons.filter((r) => r.tone === "bad").map((r) => r.text).join(", ") || "low system fit"}.` });
      }
      if (u.group === "forwards") {
        const skillN = u.fits.filter((f) => SKILL_STYLES.has(f.fit.style)).length;
        const gritN = u.fits.filter((f) => GRIT_STYLES.has(f.fit.style)).length;
        if (usageOf(u.line, u.i) === "checking" && skillN >= 2) out.push({ key: `use-${u.line.id}`, tone: "warn", text: `${u.line.name || `Line ${u.i + 1}`} has ${skillN} skill players on a checking assignment.`, fix: "Switch to attack", run: () => onDeploy?.("forwards", u.line.id, { usage: "attack" }) });
        if (usageOf(u.line, u.i) === "attack" && gritN >= 2 && u.i >= 2) out.push({ key: `use-${u.line.id}`, tone: "warn", text: `${u.line.name || `Line ${u.i + 1}`} is built to check but is told to attack.`, fix: "Switch to checking", run: () => onDeploy?.("forwards", u.line.id, { usage: "checking", zone: "defensive" }) });
      }
      if (u.chem && num(u.chem.score) != null && num(u.chem.score) < 45 && u.share >= 25) out.push({ key: `chem-${u.line.id}`, tone: "warn", text: `${u.line.name || "A top unit"} plays ${Math.round(u.share)}% of the night with weak chemistry (${u.chem.score}).` });
    }
    if (synergy.risk === "clash") out.push({ key: "sys", tone: "bad", text: `Your deployment (${Math.round(identity.riskPct)}% attacking) fights a ${system.label.toLowerCase()} coach. Expect lower buy-in.` });
    if (shareTotals && (Math.round(shareTotals.forwards) !== 100 || Math.round(shareTotals.defense) !== 100)) out.push({ key: "toi", tone: "bad", text: `Ice time must add to 100% (forwards ${Math.round(shareTotals.forwards)}%, defence ${Math.round(shareTotals.defense)}%).` });
    if (num(room.tension) != null && room.tension >= 55) out.push({ key: "room", tone: "warn", text: `Room tension is ${Math.round(room.tension)}. Locking in stable lines helps more than tinkering.` });
    return out.slice(0, 8);
  }, [units, synergy.risk, identity.riskPct, system.label, shareTotals, room.tension, onDeploy]);

  const summary = `${identity.label} · ${system.label} coach${synergy.score != null ? ` · ${synergy.score} system fit` : ""}`;
  const benchLabel = { off: "Hands off", light: "Light touch", full: "Full control" }[lineState?.coach_adjustments || "light"] || "Light touch";
  const fTot = shareTotals ? Math.round(shareTotals.forwards) : null;
  const dTot = shareTotals ? Math.round(shareTotals.defense) : null;
  const closeBoard = () => setOpen(false);

  // The open board is its own workspace (an overlay), so it never pushes the lineup off screen.
  useEffect(() => {
    if (!open) return undefined;
    const onKey = (e) => { if (e.key === "Escape") closeBoard(); };
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
  });

  return (
    <>
    {open ? <div className="sbd-scrim" onClick={closeBoard} aria-hidden="true" /> : null}
    <section className={`sbd ccx-panel ${open ? "is-open" : "is-closed"}`} aria-label="Strategy board" role={open ? "dialog" : undefined}>
      <header className="sbd-head">
        <button type="button" className="sbd-toggle" onClick={toggle} aria-expanded={open} aria-label={open ? "Close strategy board" : "Open strategy board"} title={open ? "Close strategy board" : "Open strategy board"}>
          <span className="ccx-kicker">Strategy board</span>
          <strong className="sbd-head__summary">{summary}</strong>
          <span className="sbd-caret" aria-hidden>{open ? "▾" : "▸"}</span>
        </button>
        <nav className="ccx-tabs sbd-tabs" role="tablist" aria-label="Strategy sections">
          {TABS.map(([id, label]) => (
            <button key={id} type="button" role="tab" aria-selected={open && tab === id} className={`ccx-tab ${open && tab === id ? "is-active" : ""}`} onClick={() => pickTab(id)}>
              {label}
            </button>
          ))}
        </nav>
      </header>

      {open ? <div className="sbd-body" key={tab}>
        <div className="sbd-hero">
          <div className="sbd-hero__text">
            <span className="ccx-kicker">Strategy board · {TABS.find(([id]) => id === tab)?.[1]}</span>
            <h2>{TAB_INFO[tab]?.[0]}</h2>
            <p>{TAB_INFO[tab]?.[1]}</p>
            {onJump ? <div className="sbd-jump" aria-label="Jump to a unit editor">
              <button type="button" onClick={() => onJump("even")}>Edit lines</button>
              <button type="button" onClick={() => onJump("pp")}>Power-play units</button>
              <button type="button" onClick={() => onJump("pk")}>Penalty-kill units</button>
              <button type="button" onClick={() => onJump("goalies")}>Goalies</button>
            </div> : null}
            {tab !== "perf" ? <p className="sbd-hero__save">{tab === "systems" ? <>Systems apply when you choose <b>Run this system</b>. Style dial changes use <b>Save lines</b>.</> : <>Use <b>Save lines</b> to keep deployment changes.</>}</p> : null}
          </div>
          <div className="sbd-hero__tiles">
            <div className="sbd-hero__tile"><small>Identity</small><b>{identity.label}</b></div>
            <div className={`sbd-hero__tile is-${synergy.score == null ? "mid" : fitTone(synergy.score)}`}><small>Coach alignment</small><b>{synergy.score == null ? "—" : synergy.score >= 70 ? "Strong" : synergy.score >= 52 ? "Mixed" : "Weak"}</b></div>
            <div className="sbd-hero__tile"><small>Coach</small><b>{system.label}</b></div>
            <div className="sbd-hero__tile"><small>Bench</small><b>{benchLabel}</b></div>
            <div className={`sbd-hero__tile ${fTot === 100 && dTot === 100 ? "is-good" : fTot == null ? "" : "is-bad"}`}><small>Ice time F / D</small><b>{fTot ?? "—"}% / {dTot ?? "—"}%</b></div>
          </div>
          <button type="button" className="sbd-back" onClick={closeBoard}>Collapse board</button>
        </div>
        {tab === "systems" ? <details className="sbd-inline-details"><summary>Team identity and style</summary>
          <div className="sbd-grid sbd-grid--identity">
            <article className="sbd-card sbd-card--hero">
              <span className="ccx-kicker">Tactical identity</span>
              <h3 className="sbd-identity">{identity.label}</h3>
              <p>{identity.blurb}</p>
              <p className="sbd-dim">Read from who plays and how much: every skater weighted by his unit's ice time.{identity.topStyle ? ` Most minutes go to ${(STYLE_LABEL[identity.topStyle] || cap(identity.topStyle)).toLowerCase()}s.` : ""}{identity.avgAge ? ` Minutes-weighted age ${identity.avgAge.toFixed(1)}.` : ""}</p>
            </article>
            <article className="sbd-card">
              <span className="ccx-kicker">Style dials</span>
              <Meter left="Grit" right="Skill" value={identity.skillPct} note="Read-only: set by who you dress. Change it by moving skill or heavy players in the lines below." />
              <DialSlider left="Safe" right="Aggressive" value={identity.riskPct} note="Drag: sets zone starts and line style for every line, and how active your D pairs are." onCommit={(v) => onApplyLines?.(applyRiskLevel(lineState, v), "Deployment style updated.")} />
              <DialSlider left="Spread" right="Top-heavy" value={identity.depthPct} note="Drag: shifts ice time between your top two lines and your depth." onCommit={(v) => onApplyLines?.(applySpreadLevel(lineState, v), "Ice-time spread updated.")} />
            </article>
            <article className="sbd-card">
              <span className="ccx-kicker">Coaching synergy</span>
              <h4 className="sbd-coach">{coachName} <em className="ccx-chip">{system.label}</em></h4>
              <p>{system.pitch}</p>
              <div className="sbd-synergy">
                <div className={`sbd-big is-${synergy.score == null ? "mid" : fitTone(synergy.score)}`}>{synergy.score ?? "—"}<small>system fit</small></div>
                <ul>
                  <li><b>{synergy.favoured}</b> of {synergy.total} dressed skaters play a style he favours ({system.favored.slice(0, 4).map((k) => (STYLE_LABEL[k] || k).toLowerCase()).join(", ")}).</li>
                  {synergy.clashes.length ? <li className="is-bad"><b>{synergy.clashes.length}</b> clash: {synergy.clashes.slice(0, 3).map((f) => f.p.name).join(", ")}.</li> : <li>No dressed player plays a style he punishes.</li>}
                  <li className={synergy.risk === "clash" ? "is-bad" : synergy.risk === "match" ? "is-good" : ""}>{synergy.risk === "clash" ? "Your deployment pulls against his system." : synergy.risk === "match" ? "Your deployment matches his system." : "Deployment is neutral for his system."}</li>
                </ul>
              </div>
            </article>
          </div>
        </details> : null}

        {tab === "deploy" ? <details className="sbd-inline-details"><summary>Unit tactics and coach autonomy</summary>
          <div className="sbd-grid sbd-grid--tactics">
            <article className="sbd-card sbd-span">
              <span className="ccx-kicker">Bench management</span>
              <h4>How much the coach overrides your plan in-game</h4>
              <Choice value={lineState?.coach_adjustments || "light"} onPick={(id) => onCoach?.(id)} options={[
                ["off", "Hands off", "Follows your ice-time shares exactly"],
                ["light", "Light touch", "Small tweaks for fatigue and penalties"],
                ["full", "Full control", "Shortens the bench when trailing, rides a hot line"],
              ]} />
            </article>
            {units.filter((u) => u.group === "forwards").map((u) => (
              <article key={u.line.id} className="sbd-card">
                <span className="ccx-kicker">{u.line.name || `Line ${u.i + 1}`} · {u.role}</span>
                <div className="sbd-ctl"><span>Zone starts</span><Choice value={zoneOf(u.line, u.i)} onPick={(zone) => onDeploy?.("forwards", u.line.id, { zone })} options={[["offensive", "Offensive", "More O-zone faceoffs: offence up, risk up"], ["defensive", "Defensive", "Own-end draws: protects leads, needs centres who win draws"]]} /></div>
                <div className="sbd-ctl"><span>Line style</span><Choice value={usageOf(u.line, u.i)} onPick={(usage) => onDeploy?.("forwards", u.line.id, { usage })} options={[["attack", "Attack", "Pinch, shoot, create"], ["checking", "Checking", "Chip, cycle, deny"]]} /></div>
                <p className="sbd-dim">{u.roleWhy}</p>
              </article>
            ))}
            {units.filter((u) => u.group === "defense").map((u) => (
              <article key={u.line.id} className="sbd-card">
                <span className="ccx-kicker">{u.line.name || `Pair ${u.i + 1}`} · {u.role}</span>
                <div className="sbd-ctl"><span>Matchup</span><Choice value={pairRoleOf(u.line, u.i)} onPick={(pair_role) => onDeploy?.("defense", u.line.id, { pair_role })} options={[["shutdown", "Shutdown", "Faces top lines"], ["neutral", "Neutral", "Fair minutes"], ["offensive", "Offensive", "Activates, O-zone draws"], ["sheltered", "Sheltered", "Easy minutes"]]} /></div>
                <p className="sbd-dim">{u.roleWhy}</p>
              </article>
            ))}
          </div>
        </details> : null}

        {tab === "deploy" ? (
          <div className="sbd-deploy">
            {[["forwards", "Forward lines"], ["defense", "Defence pairs"]].map(([group, title]) => {
              const rows = units.filter((u) => u.group === group);
              const total = shareTotals ? Math.round(shareTotals[group]) : Math.round(rows.reduce((a, u) => a + u.share, 0));
              return (
                <article key={group} className="sbd-card">
                  <div className="sbd-card__top"><span className="ccx-kicker">{title}</span><span className={`ccx-stamp ${total === 100 ? "is-good" : "is-bad"}`}>{total}%</span></div>
                  <div className="sbd-stack" aria-hidden>
                    {rows.map((u) => <i key={u.line.id} style={{ flexGrow: Math.max(1, u.share) }} className={`is-${u.i}`}>{Math.round(u.share)}%</i>)}
                  </div>
                  <p className="sbd-dim">Estimated for {PLANNING_MINUTES.EV} minutes at even strength.</p>
                  <table className="ccx-table sbd-toi">
                    <thead><tr><th>Unit</th><th>Role</th><th>Share</th><th>~Min</th><th>Fit</th><th /></tr></thead>
                    <tbody>
                      {rows.map((u) => (
                        <tr key={u.line.id}>
                          <td><b>{u.line.name || `${group === "defense" ? "Pair" : "Line"} ${u.i + 1}`}</b><small>{u.fits.map((f) => f.p.name.split(" ").slice(-1)[0]).join(" · ") || "Empty"}</small></td>
                          <td title={u.roleWhy}>{u.role}</td>
                          <td className="is-num">{Math.round(u.share)}%</td>
                          <td className="is-num">{u.minutes}</td>
                          <td className={`is-num is-${u.fitAvg == null ? "mid" : fitTone(u.fitAvg)}`}>{u.fitAvg == null ? "—" : Math.round(u.fitAvg)}</td>
                          <td className="sbd-steps">
                            <button type="button" className="ccx-btn ccx-btn--sm" onClick={() => onShareSet?.(group, u.line.id, Math.max(0, Math.round(u.share) - 1))} aria-label="Less ice time">−</button>
                            <button type="button" className="ccx-btn ccx-btn--sm" onClick={() => onShareSet?.(group, u.line.id, Math.min(100, Math.round(u.share) + 1))} aria-label="More ice time">+</button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </article>
              );
            })}
            <article className="sbd-card sbd-span">
              <span className="ccx-kicker">Tactical fit by player</span>
              <div className="sbd-fitlist">
                {units.map((u) => (
                  <div key={`${u.group}-${u.line.id}`} className="sbd-fitunit">
                    <div className="sbd-fitunit__head"><b>{u.line.name || `${u.group === "defense" ? "Pair" : "Line"} ${u.i + 1}`}</b><span>{u.role}</span></div>
                    {u.fits.map((f) => (
                      <div key={f.p.id} className="sbd-fitrow">
                        <span className={`sbd-fitbadge is-${fitTone(f.fit.score)}`}>{f.fit.score}</span>
                        <span className="sbd-fitrow__who"><b>{f.slot} {f.p.name}</b><small>{STYLE_LABEL[f.fit.style] || cap(f.fit.style) || "Role unknown"}</small></span>
                        <span className="sbd-fitrow__why">{f.fit.reasons.length ? f.fit.reasons.map((r, k) => <em key={k} className={`is-${r.tone}`}>{r.text}</em>) : <em>neutral fit</em>}</span>
                      </div>
                    ))}
                  </div>
                ))}
              </div>
            </article>
          </div>
        ) : null}

        {tab === "perf" ? (
          <PerfPanel
            units={units} getUnitResults={getUnitResults} playerMap={playerMap} stats={playerStats || {}} lineState={lineState}
            record={record} gp={gp} gf={gf} ga={ga} room={room} chemReport={chemReport} identity={identity} hubTeam={hubTeam || {}}
            onApplyLines={onApplyLines}
          />
        ) : null}

        {tab === "systems" ? <SystemsPanel lineState={lineState} playerMap={playerMap} /> : null}

        {tab === "deploy" && suggestions.length ? <details className="sbd-inline-details"><summary>Staff observations ({suggestions.length})</summary>
          <div className="sbd-adjust">
            {suggestions.length ? suggestions.map((sg) => (
              <div key={sg.key} className={`sbd-tip is-${sg.tone}`}>
                <span className="sbd-tip__mark" aria-hidden>{sg.tone === "bad" ? "!" : "?"}</span>
                <p>{sg.text}</p>
                {sg.fix ? <button type="button" className="ccx-btn ccx-btn--primary ccx-btn--sm" onClick={sg.run}>{sg.fix}</button> : null}
              </div>
            )) : (
              <div className="sbd-tip is-good"><span className="sbd-tip__mark" aria-hidden>✓</span><p>No red flags. Every unit has a job that suits it, and the coach is on board.</p></div>
            )}
          </div>
        </details> : null}
      </div> : null}
    </section>
    </>
  );
}
