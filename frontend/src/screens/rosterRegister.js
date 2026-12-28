import React, { useState } from "react";

export const ROSTER_VIEWS = [
  { id: "overview", label: "Overview" },
  { id: "stats", label: "Stats" },
  { id: "contracts", label: "Contracts" },
  { id: "growth", label: "Growth" },
  { id: "usage", label: "Usage" },
  { id: "mood", label: "Health & mood" },
  { id: "attributes", label: "Attributes" },
  { id: "depth", label: "Depth chart" },
];

export const POS_GROUPS = ["Forwards", "Defence", "Goalies"];

/** Attribute search keys — match backend PLAYER_ATTR_GROUPS (player row ``attr``). */
export const ATTR_SEARCH_OPTIONS = [
  { value: "", label: "Any attribute" },
  { value: "phy", label: "Physicality" },
  { value: "str", label: "Strength" },
  { value: "chk", label: "Checking" },
  { value: "agg", label: "Aggression" },
  { value: "dur", label: "Durability" },
  { value: "spd", label: "Speed" },
  { value: "skt", label: "Skating" },
  { value: "sht", label: "Shooting" },
  { value: "net", label: "Net-front" },
  { value: "pas", label: "Passing" },
  { value: "hnd", label: "Hands" },
  { value: "def", label: "Defence" },
  { value: "fo", label: "Faceoffs" },
  { value: "iq", label: "Hockey IQ" },
  { value: "gk", label: "Goaltending" },
  { value: "ht", label: "Height (cm)" },
  { value: "wt", label: "Weight (kg)" },
];

export function attrLabel(key) {
  return (ATTR_SEARCH_OPTIONS.find((o) => o.value === key) || {}).label || "";
}

/** Value of one search attribute (``attr`` row from the backend), or null when unknown. */
export function attrValue(player, key) {
  if (!key) return null;
  const a = player?.attr || player?.raw?.attr || player?.source?.attr;
  const v = a ? a[key] : null;
  return v == null || !Number.isFinite(Number(v)) ? null : Number(v);
}

export function sizeLine(player) {
  const h = attrValue(player, "ht");
  const w = attrValue(player, "wt");
  if (!h && !w) return "";
  const inches = h ? Math.round(h / 2.54) : 0;
  const ht = h ? `${Math.floor(inches / 12)}'${inches % 12}"` : "";
  const wt = w ? `${Math.round(w * 2.2046)} lb` : "";
  return [ht, wt].filter(Boolean).join(" · ");
}

function num(value) {
  const n = Number(value);
  return Number.isFinite(n) ? n : 0;
}

function text(value, empty = "") {
  if (value == null) return empty;
  const s = String(value).trim();
  return s && s !== "—" ? s : empty;
}

function millions(value) {
  const n = num(value);
  if (n <= 0) return 0;
  return n > 1000 ? n / 1000000 : n;
}

export function contractRead(player) {
  const cap = millions(player?.contract?.capHit);
  const ovr = num(player?.ovr || player?.trueOverall);
  const term = num(player?.contract?.term);
  const expected = Math.max(0.75, (ovr - 74) * 0.72);
  let tone = "fair";
  let label = "In line with his play";
  if (cap > 0 && cap < expected * 0.72) {
    tone = "surplus";
    label = "Team-friendly";
  } else if (cap > expected * 1.28) {
    tone = "concern";
    label = "Heavy for his play";
  }
  if (player?.contract?.isSigned && term <= 1) {
    if (tone !== "concern") tone = "expiring";
    label = tone === "concern" ? "Heavy, and it ends this year" : "Decision this summer";
  }
  if (!player?.contract?.isSigned) {
    tone = "fair";
    label = "Unsigned";
  }
  return { tone, label, cap, expected, term, signed: Boolean(player?.contract?.isSigned) };
}

// Same wording everywhere on the board. `term` is years left (the Cap Ledger's
// number); 0 on a signed deal is a July 1 free agent in the offseason.
function termWords(money, long = false) {
  if (!money?.signed && !money?.term) return "";
  if (money.term <= 0) return "Expiring";
  if (money.term <= 1) return "Final year";
  return long ? `${money.term} years left` : `${money.term} yrs`;
}

export function posGroup(position) {
  const pos = String(position || "").toUpperCase();
  if (pos === "G") return "Goalies";
  if (pos === "D" || pos === "LD" || pos === "RD") return "Defence";
  return "Forwards";
}

export function rosterShape(players) {
  const groups = { Forwards: [], Defence: [], Goalies: [] };
  (players || []).forEach((player) => {
    const ovr = num(player?.ovr);
    if (ovr > 0) groups[posGroup(player?.position)].push(ovr);
  });
  const avg = (rows) => (rows.length ? rows.reduce((s, n) => s + n, 0) / rows.length : 0);
  const reads = Object.entries(groups)
    .filter(([, rows]) => rows.length)
    .map(([name, rows]) => ({ name, avg: avg(rows), count: rows.length }));
  if (!reads.length) return { headline: "—", detail: "" };
  const ranked = [...reads].sort((a, b) => b.avg - a.avg);
  const strong = ranked[0];
  const soft = ranked[ranked.length - 1];
  const detail = reads.map((row) => `${row.name} ${row.avg.toFixed(1)}`).join(" · ");
  const headline = soft.name;
  return { headline, detail, strong: strong.name, soft: soft.name };
}

export function ageBands(players) {
  const bands = { "24 and under": 0, "25–29": 0, "30+": 0 };
  (players || []).forEach((player) => {
    const age = num(player?.age);
    if (!age) return;
    if (age <= 24) bands["24 and under"] += 1;
    else if (age <= 29) bands["25–29"] += 1;
    else bands["30+"] += 1;
  });
  return Object.entries(bands)
    .map(([label, count]) => `${count} at ${label}`)
    .join(" · ");
}

export function expiryGroups(players) {
  const groups = { "This year": 0, "Next year": 0, "Later": 0 };
  (players || []).forEach((player) => {
    const term = num(player?.contract?.term);
    if (!player?.contract?.isSigned) return;
    if (term <= 1) groups["This year"] += 1;
    else if (term === 2) groups["Next year"] += 1;
    else groups.Later += 1;
  });
  return groups;
}

function remember(map, id, patch) {
  const key = String(id || "");
  if (!key) return;
  const row = map.get(key) || { slot: "", unit: "", special: [], mates: [] };
  Object.assign(row, patch);
  map.set(key, row);
}

export function unitLines(node) {
  if (!node || typeof node !== "object") return null;
  if (node.forwards || node.defense || node.goalies) return node;
  if (node.lines && typeof node.lines === "object") return unitLines(node.lines);
  return null;
}

function walkUnit(map, node, kind) {
  const lines = unitLines(node);
  if (!lines) return;
  (lines.forwards || []).forEach((line, index) => {
    const slots = line?.slots || {};
    const ids = Object.values(slots).map((id) => String(id || "")).filter(Boolean);
    Object.entries(slots).forEach(([slot, id]) => {
      if (!id) return;
      const label = `${line.name || `Line ${index + 1}`} · ${slot}`;
      const prev = map.get(String(id)) || { slot: "", unit: "", special: [], mates: [] };
      if (kind === "es") {
        remember(map, id, {
          slot: label,
          unit: line.name || `Line ${index + 1}`,
          special: prev.special,
          mates: ids.filter((mate) => mate !== String(id)),
        });
      } else {
        const special = prev.special.includes(label) ? prev.special : prev.special.concat(label);
        remember(map, id, { ...prev, special });
      }
    });
  });
  (lines.defense || []).forEach((line, index) => {
    const slots = line?.slots || {};
    const ids = Object.values(slots).map((id) => String(id || "")).filter(Boolean);
    Object.entries(slots).forEach(([slot, id]) => {
      if (!id) return;
      const label = `${line.name || `Pair ${index + 1}`} · ${slot}`;
      const prev = map.get(String(id)) || { slot: "", unit: "", special: [], mates: [] };
      if (kind === "es") {
        remember(map, id, {
          slot: label,
          unit: line.name || `Pair ${index + 1}`,
          special: prev.special,
          mates: ids.filter((mate) => mate !== String(id)),
        });
      } else {
        const special = prev.special.includes(label) ? prev.special : prev.special.concat(label);
        remember(map, id, { ...prev, special });
      }
    });
  });
  (lines.goalies || []).forEach((line) => {
    Object.entries(line?.slots || {}).forEach(([slot, id]) => {
      if (!id) return;
      const prev = map.get(String(id)) || { slot: "", unit: "", special: [], mates: [] };
      remember(map, id, { ...prev, slot: slot, unit: "Goal" });
    });
  });
}

export function buildDeploymentMap(linesRoot) {
  const map = new Map();
  const root = linesRoot && typeof linesRoot === "object" ? linesRoot : {};
  walkUnit(map, root.even_strength || root.evenStrength, "es");
  ["powerplay", "power_play", "pp", "penaltykill", "penalty_kill", "pk", "shorthanded"].forEach((key) => {
    if (root[key]) walkUnit(map, root[key], "st");
  });
  return map;
}

export function deploymentFor(map, player) {
  if (!map || !player) return { slot: "", unit: "", special: [], mates: [] };
  const id = String(player.id || player.player_id || player.key || "");
  return map.get(id) || { slot: "", unit: "", special: [], mates: [] };
}

function stats(player) {
  return player?.season_stats || {};
}

function traitLine(player) {
  const dossier = player?.humanDossier || {};
  const summary = text(dossier?.character?.summary_line);
  if (summary) return summary;
  const chips = Array.isArray(dossier?.character?.descriptors) ? dossier.character.descriptors : [];
  return chips.filter(Boolean).slice(0, 2).join(" · ");
}

function moraleLine(player) {
  const fromFile = text(player?.humanDossier?.current_state?.morale_tier);
  if (fromFile) return fromFile;
  const morale = num(player?.morale);
  if (!morale) return "";
  if (morale >= 80) return "Content";
  if (morale >= 60) return "Even";
  return "Unhappy";
}

/**
 * The season a player's numbers come from: this one, his minor-league/junior one, or
 * the last completed one before the puck drops. `from` is "now", a league, or a season label.
 */
export function seasonLine(player) {
  const s = stats(player);
  if (num(s.gp)) return { ...s, from: "now" };
  const m = player?.minor_season;
  if (m && num(m.gp)) {
    return {
      gp: num(m.gp), g: num(m.g), a: num(m.a), pts: num(m.pts), ppg: num(m.pts) / num(m.gp),
      wins: num(m.w ?? m.wins), losses: num(m.l ?? m.losses), otl: num(m.otl),
      svPct: num(m.sv_pct), gaa: num(m.gaa), from: text(m.league, "Junior"), minor: true,
    };
  }
  const all = Array.isArray(player?.career_seasons) ? player.career_seasons : [];
  const done = all.filter((r) => !r?.is_current_season);
  const pool = done.length ? done : all;
  const r = pool[pool.length - 1];
  const gp = num(r?.gp ?? r?.games_played);
  if (!r || !gp) return null;
  const pts = num(r.pts ?? r.points);
  return {
    gp, g: num(r.g ?? r.goals), a: num(r.a ?? r.assists), pts, ppg: pts / gp,
    plusMinus: r.plus_minus ?? r.plusMinus ?? null,
    shots: num(r.shots ?? r.sog), hits: num(r.hits), blocks: num(r.blocks ?? r.blk),
    wins: num(r.wins ?? r.w), losses: num(r.losses ?? r.l), otl: num(r.otl),
    svPct: num(r.sv_pct ?? r.save_pct), gaa: num(r.gaa), shutouts: num(r.shutouts ?? r.so),
    from: text(r.season ?? r.year, "last season"),
  };
}

const NO = { v: "" };
const stat = (key, label, w, read, sort) => ({
  key, label, w, sort,
  cell: (p, ctx) => {
    const line = ctx.season(p);
    return line ? { v: read(line) } : NO;
  },
});
const some = (v) => (num(v) ? v : "");
const pct3 = (v) => {
  const n = num(v) > 1 ? num(v) / 100 : num(v);
  return n ? n.toFixed(3).replace(/^0/, "") : "";
};
const record = (s) => `${num(s.wins)}-${num(s.losses)}-${num(s.otl)}`;
const signed = (v) => (v == null || v === "" ? "" : num(v) > 0 ? `+${num(v)}` : String(num(v)));

const GP = {
  key: "gp", label: "GP", w: "minmax(36px,.45fr)", sort: "gp_desc",
  cell: (p, ctx) => {
    const line = ctx.season(p);
    return line ? { v: line.gp, sub: line.minor ? line.from : "" } : { v: "", sub: "No games" };
  },
};
const AGE = { key: "age", label: "Age", w: "minmax(36px,.45fr)", sort: "age_asc", cell: (p) => ({ v: num(p?.age) ? Math.round(num(p.age)) : "" }) };
const moneyTone = { surplus: "good", concern: "bad", expiring: "warn" };
const CAP = {
  key: "cap", label: "Cap hit", w: "minmax(88px,.95fr)", sort: "salary_desc",
  cell: (p) => {
    const m = contractRead(p);
    if (!m.signed && !m.cap) return { v: "Unsigned", tone: "warn" };
    return { v: m.cap ? `$${m.cap.toFixed(2)}M` : "", sub: termWords(m), tone: m.signed && m.term <= 1 ? "warn" : "" };
  },
};
const MOOD = {
  key: "mood", label: "Mood", w: "minmax(70px,.8fr)", sort: "morale_desc", text: true,
  cell: (p) => {
    const m = num(p?.morale);
    return { v: moraleLine(p), tone: !m ? "" : m >= 80 ? "good" : m >= 60 ? "" : "bad" };
  },
};
const LINEUP = {
  key: "lineup", label: "Line", w: "minmax(96px,1fr)", text: true,
  cell: (p, ctx) => {
    const d = ctx.deploy(p);
    if (d.unit || d.slot) {
      const units = [...new Set((d.special || []).map((x) => String(x).split(" · ")[0]))];
      return { v: d.unit === "Goal" ? d.slot : d.unit, sub: units.slice(0, 2).join(" + ") };
    }
    return ctx.dressed ? { v: "Not dressed", tone: "warn", sub: text(p?.stage) } : { v: ctx.role(p) };
  },
};
const words = (key, label, w, cell, sort) => ({ key, label, w, cell, sort, text: true });

function coachWords(p) {
  const raw = p?.coach_trust ?? p?.coachTrust ?? p?.raw?.coach_trust ?? p?.source?.coach_trust;
  return levelWords(text(p?.humanDossier?.trusts?.coach), raw, "Trusts him", "Earning it", "On a short leash");
}
function roleWords(p) {
  const raw = p?.role_satisfaction ?? p?.roleSatisfaction ?? p?.raw?.role_satisfaction ?? p?.source?.role_satisfaction;
  return levelWords(text(p?.humanDossier?.current_state?.role_satisfaction || p?.humanDossier?.state?.role_satisfaction), raw, "Happy", "Accepts it", "Wants more");
}
function levelWords(known, raw, hi, mid, lo) {
  const has = raw != null && raw !== "" && Number.isFinite(Number(raw));
  const n = Number(raw);
  const tone = !has ? "" : n >= 70 ? "good" : n >= 45 ? "" : "bad";
  return { v: known || (has ? (n >= 70 ? hi : n >= 45 ? mid : lo) : ""), tone };
}
function waiverWords(p) {
  const exempt = p?.waiver_exempt ?? p?.waiverExempt;
  if (exempt === true) return "Exempt";
  if (exempt === false) return "Needs waivers";
  return text(p?.waiver_status || p?.waiverStatus);
}

const ATTR = (key, label) => ({
  key: `a-${key}`, label: label || attrLabel(key), w: "minmax(50px,.7fr)", sort: `attr:${key}`,
  cell: (p) => {
    const v = attrValue(p, key);
    return { v: v == null ? "" : v, tone: v == null ? "" : v >= 85 ? "good" : v < 65 ? "bad" : "" };
  },
});
const SIZE = { key: "size", label: "Size", w: "minmax(100px,1fr)", sort: "height_desc", text: true, cell: (p) => ({ v: sizeLine(p) }) };

/** Columns after Player / Pos / OVR / Potential. ctx: { season, deploy, role, dressed, nameOf, health }. */
export function boardColumns(view, goalie, attrKey = "", hasLines = false) {
  const n = "minmax(38px,.5fr)";
  if (view === "stats") {
    return goalie
      ? [GP, stat("rec", "Record", "minmax(84px,.8fr)", record, "wins_desc"), stat("sv", "Save %", "minmax(70px,.7fr)", (s) => pct3(s.svPct), "sv_desc"), stat("gaa", "GAA", "minmax(60px,.6fr)", (s) => (num(s.gaa) ? num(s.gaa).toFixed(2) : "")), stat("so", "Shutouts", "minmax(80px,.7fr)", (s) => s.shutouts ?? ""), stat("saves", "Saves", "minmax(66px,.6fr)", (s) => some(s.saves))]
      : [GP, stat("g", "G", n, (s) => s.g, "goals_desc"), stat("a", "A", n, (s) => s.a, "assists_desc"), stat("pts", "PTS", n, (s) => s.pts, "points_desc"), stat("ppg", "Per game", "minmax(62px,.6fr)", (s) => num(s.ppg).toFixed(2), "ppg_desc"), stat("pm", "+/-", n, (s) => signed(s.plusMinus)), stat("sog", "Shots", "minmax(48px,.5fr)", (s) => some(s.shots)), stat("hits", "Hits", n, (s) => some(s.hits)), stat("blk", "Blocks", "minmax(52px,.5fr)", (s) => some(s.blocks)), stat("toi", "Ice time", "minmax(62px,.6fr)", (s) => clock(s.toi))];
  }
  if (view === "contracts") {
    return [
      { ...CAP, cell: (p) => ({ ...CAP.cell(p), sub: "" }) },
      words("term", "Years left", "minmax(76px,.8fr)", (p) => { const m = contractRead(p); return { v: termWords(m), tone: m.signed && m.term <= 1 ? "warn" : "" }; }, "term_desc"),
      words("value", "Value", "minmax(104px,1.5fr)", (p) => { const m = contractRead(p); return { v: m.label, tone: moneyTone[m.tone] || "" }; }),
      words("clause", "Clause", "minmax(62px,1fr)", (p) => ({ v: text(p?.contract?.clauseDisplay || p?.contract?.clause, "None") })),
      words("waivers", "Waivers", "minmax(84px,1fr)", (p) => ({ v: waiverWords(p) })),
      words("trade", "Wants out?", "minmax(78px,1fr)", (p) => { const t = text(p?.tradeStabilityConcern?.label); return { v: t || "No", tone: t ? "bad" : "" }; }),
    ];
  }
  if (view === "growth") {
    return [
      AGE,
      { key: "room", label: "Room", w: "minmax(60px,.5fr)", sort: "room_desc", cell: (p) => { const d = Math.round(num(p?.potentialScore)) - Math.round(num(p?.ovr)); return d > 0 ? { v: `+${d}`, tone: d >= 5 ? "good" : "" } : { v: "0" }; } },
      words("stage", "Career stage", "minmax(160px,1.5fr)", (p) => ({ v: text(p?.stage) })),
      GP,
    ];
  }
  if (view === "usage") {
    return [
      words("slot", "Line", "minmax(104px,1fr)", (p, ctx) => { const d = ctx.deploy(p); return d.slot ? { v: d.slot } : ctx.dressed ? { v: "Not dressed", tone: "warn" } : NO; }),
      words("special", "Special teams", "minmax(110px,1.2fr)", (p, ctx) => ({ v: (ctx.deploy(p).special || []).slice(0, 2).join(", ") })),
      words("mates", "Plays with", "minmax(130px,1.7fr)", (p, ctx) => ({ v: (ctx.deploy(p).mates || []).map(ctx.nameOf).filter(Boolean).join(", ") })),
      stat("toi", "Ice time", "minmax(62px,.6fr)", (s) => clock(s.toi)),
      GP,
    ];
  }
  if (view === "mood") {
    return [
      words("health", "Health", "minmax(86px,1.1fr)", (p, ctx) => ctx.health(p)),
      { key: "fatigue", label: "Fatigue", w: "minmax(58px,.6fr)", sort: "fatigue_desc", cell: (p) => { const f = Math.round(num(p?.fatigue)); return { v: `${f}%`, tone: f >= 70 ? "bad" : f >= 45 ? "warn" : "" }; } },
      MOOD,
      words("coach", "Coach", "minmax(84px,1fr)", coachWords),
      words("fit", "On his role", "minmax(84px,1fr)", roleWords),
      words("trait", "Personality", "minmax(116px,1.8fr)", (p) => ({ v: traitLine(p) })),
    ];
  }
  if (view === "attributes") {
    const base = goalie ? ["gk", "iq", "agg", "dur"] : ["spd", "skt", "sht", "pas", "def", "phy", "iq"];
    const keys = attrKey && !["ht", "wt"].includes(attrKey) ? [attrKey, ...base.filter((k) => k !== attrKey)] : base;
    return [...keys.map((k) => ATTR(k, k === "phy" ? "Physical" : k === "gk" ? "Goaltending" : "")), SIZE];
  }
  // Lines are only saved for the user's own club; everyone else shows his career stage.
  const role = hasLines ? LINEUP : { ...LINEUP, label: "Career stage" };
  return goalie
    ? [role, GP, stat("rec", "Record", "minmax(84px,.8fr)", record, "wins_desc"), stat("sv", "Save %", "minmax(66px,.6fr)", (s) => pct3(s.svPct), "sv_desc"), stat("gaa", "GAA", "minmax(52px,.5fr)", (s) => (num(s.gaa) ? num(s.gaa).toFixed(2) : "")), AGE, CAP, MOOD]
    : [role, GP, stat("g", "G", n, (s) => s.g, "goals_desc"), stat("a", "A", n, (s) => s.a, "assists_desc"), stat("pts", "PTS", "minmax(52px,.5fr)", (s) => s.pts, "points_desc"), AGE, CAP, MOOD];
}

function clock(minutes) {
  const m = num(minutes);
  if (m <= 0) return "";
  const secs = Math.round(m * 60);
  return `${Math.floor(secs / 60)}:${String(secs % 60).padStart(2, "0")}`;
}

function playerName(players, id) {
  const row = (players || []).find((player) => String(player.id || player.player_id || player.key) === String(id));
  return row?.name || "Open";
}

function row(label, value) {
  const shown = text(value);
  if (!shown) return null;
  return { label, value: shown };
}

export function inspectorSections(player, deploy, teammates) {
  if (!player) return [];
  const money = contractRead(player);
  const s = stats(player);
  const life = player?.humanDossier?.life?.summary;
  const history = Array.isArray(player?.development_history) ? player.development_history : [];
  const last = history.length ? history[history.length - 1] : null;
  const samePos = (teammates || [])
    .filter((other) => other.key !== player.key && posGroup(other.position) === posGroup(player.position))
    .slice(0, 3)
    .map((other) => other.name)
    .join(", ");
  const younger = (teammates || [])
    .filter((other) => other.key !== player.key && posGroup(other.position) === posGroup(player.position) && num(other.age) > 0 && num(other.age) < num(player.age) - 2)
    .slice(0, 2)
    .map((other) => `${other.name} (${other.age})`)
    .join(", ");
  const acquired = text(player?.acquired || player?.acquisition || player?.how_acquired);
  const sections = [
    {
      title: "Who he is",
      rows: [
        row("Hand", player.hand),
        row("Birthday", player.birthday),
        row("Nationality", player.nat),
        row("Size", [player.hgt, player.wgt].filter((part) => text(part)).join(" · ")),
        row("How he joined", acquired),
        row("Archetype", player.archetype),
      ].filter(Boolean),
    },
    {
      title: "What he wants",
      rows: [
        row("Standout traits", traitLine(player)),
        row("Morale", moraleLine(player)),
        row("Role fit", player?.humanDossier?.current_state?.role_satisfaction),
        row("Coach trust", player?.humanDossier?.trusts?.coach),
        row("Ambition", player?.humanDossier?.character?.values?.find?.((item) => /ambition/i.test(item?.label || ""))?.tier),
      ].filter(Boolean),
    },
    {
      title: "Where he plays",
      rows: [
        row("Current slot", deploy?.slot || "Not in the saved lineup"),
        row("Special teams", (deploy?.special || []).join(", ") || player.specialTeams),
        row("Career stage", player.stage),
        row("Linemates", (deploy?.mates || []).map((id) => playerName(teammates, id)).filter((name) => name && name !== "Open").join(", ")),
      ].filter(Boolean),
    },
    {
      title: "How he is playing",
      rows: [
        row("Season", goalieLine(player, s)),
        row("Offense / defense", ratingSplit(player)),
        row("Season trend", Math.abs(num(player.growth)) >= 0.3 ? (num(player.growth) > 0 ? "Production and rating are up" : "Rating has slipped") : ""),
        row("Last tracked overall", last?.ovr || last?.ovr_after),
      ].filter(Boolean),
    },
    {
      title: "The contract",
      rows: [
        row("Cap hit", money.cap ? `$${money.cap.toFixed(2)}M` : ""),
        row("Salary", salaryLine(player)),
        row("Term", termWords(money, true)),
        row("Clause", player?.contract?.clauseDisplay || player?.contract?.clause),
        row("Read", money.label),
        row("If he leaves", money.cap ? `About $${money.cap.toFixed(2)}M comes off the cap` : ""),
      ].filter(Boolean),
    },
    {
      title: "The rest of the room",
      rows: [
        row("Same position", samePos),
        row("Younger options", younger),
        row("Waivers", player.waiver_exempt === true || player.waiverExempt === true ? "Exempt" : player.waiver_exempt === false || player.waiverExempt === false ? "Needs waivers to go down" : ""),
        row("Trade temperature", player?.tradeStabilityConcern?.label),
      ].filter(Boolean),
    },
  ];
  if (life) {
    sections.push({
      title: "Private file",
      note: "Simulated for this save. It is not a real biography.",
      rows: [row("Home life", life)].filter(Boolean),
    });
  }
  return sections.filter((section) => section.rows.length);
}

function goalieLine(player, s) {
  if (String(player?.position || "").toUpperCase() === "G") {
    if (!num(s.gp) && !num(s.wins)) return "";
    return `${num(s.gp)} GP · ${num(s.wins)}-${num(s.losses)}-${num(s.otl)}`;
  }
  if (!num(s.gp) && !num(s.pts)) return "";
  return `${num(s.gp)} GP · ${num(s.g)}-${num(s.a)}-${num(s.pts)}`;
}

function ratingSplit(player) {
  const summary = player?.rating_summary || {};
  const off = num(summary.offense);
  const def = num(summary.defense);
  if (!off && !def) return "";
  return `Offense ${Math.round(off || 0)} · Defense ${Math.round(def || 0)}`;
}

function salaryLine(player) {
  const salary = millions(player?.contract?.salary);
  const cap = millions(player?.contract?.capHit);
  if (!salary || Math.abs(salary - cap) < 0.05) return "";
  return `$${salary.toFixed(2)}M salary, $${cap.toFixed(2)}M cap hit`;
}

export function RosterInspector({ player, deploy, teammates, onOpenFile, onTrade }) {
  const [showPrivate, setShowPrivate] = useState(false);
  if (!player) {
    return (
      <aside className="rreg-file">
        <p>Select a player. The file shows deployment, contract, and the traits that actually differ.</p>
      </aside>
    );
  }
  const sections = inspectorSections(player, deploy, teammates).filter((section) => showPrivate || section.title !== "Private file");
  return (
    <aside className="rreg-file">
      <header>
        <div>
          <strong>{player.name}</strong>
          <span>{player.position} · {player.age} · {player.stage}</span>
        </div>
        <div className="rreg-file__actions">
          <button type="button" onClick={onOpenFile}>Full file</button>
          {onTrade ? <button type="button" onClick={onTrade}>Trade desk</button> : null}
        </div>
      </header>
      {sections.map((section) => (
        <section key={section.title}>
          <h4>{section.title}</h4>
          {section.note ? <p className="rreg-file__note">{section.note}</p> : null}
          <dl>
            {section.rows.map((item) => (
              <div key={item.label}>
                <dt>{item.label}</dt>
                <dd>{item.value}</dd>
              </div>
            ))}
          </dl>
        </section>
      ))}
      {player?.humanDossier?.life?.summary ? (
        <button type="button" className="rreg-file__private" onClick={() => setShowPrivate((value) => !value)}>
          {showPrivate ? "Hide simulated home life" : "Simulated home life"}
        </button>
      ) : null}
    </aside>
  );
}
