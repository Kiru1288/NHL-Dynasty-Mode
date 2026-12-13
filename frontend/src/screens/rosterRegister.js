import React, { useState } from "react";

export const ROSTER_VIEWS = [
  { id: "overview", label: "Overview" },
  { id: "performance", label: "Performance" },
  { id: "financial", label: "Financial" },
  { id: "development", label: "Development" },
  { id: "deployment", label: "Deployment" },
  { id: "health", label: "Health" },
  { id: "relationships", label: "Relationships" },
  { id: "transactions", label: "Transactions" },
  { id: "attributes", label: "Attributes" },
  { id: "depth", label: "Depth" },
];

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
  if (term > 0 && term <= 1) {
    if (tone !== "concern") tone = "expiring";
    label = tone === "concern" ? "Heavy, and it ends this year" : "Decision this summer";
  }
  if (!player?.contract?.isSigned) {
    tone = "fair";
    label = "Unsigned";
  }
  return { tone, label, cap, expected, term };
}

function posGroup(position) {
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
    if (!player?.contract?.isSigned || term <= 0) return;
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

function unitLines(node) {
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
  if (morale >= 70) return "Content";
  if (morale >= 45) return "Even";
  return "Unhappy";
}

export function viewHeaders(view, attrKey = "") {
  if (view === "attributes") {
    const first = attrKey && !["phy", "ht", "wt"].includes(attrKey) ? attrLabel(attrKey) : "Physicality";
    return ["Player", "Pos", "OVR · POT", first, "Skating", "Shoot / GK", "Size"];
  }
  if (view === "performance") return ["Player", "Pos", "OVR · POT", "GP", "G / W", "A / SV%", "PTS / GAA"];
  if (view === "financial") return ["Player", "Pos", "OVR · POT", "Cap hit", "Term", "Clause", "Read"];
  if (view === "development") return ["Player", "Pos", "OVR · POT", "Age", "Outlook", "Trend", "Stage"];
  if (view === "deployment") return ["Player", "Pos", "OVR · POT", "Slot", "Unit", "Special teams", "Calibre"];
  if (view === "health") return ["Player", "Pos", "OVR · POT", "Status", "Fatigue", "Morale", "Injury"];
  if (view === "relationships") return ["Player", "Pos", "OVR · POT", "Morale", "Trait", "Coach", "Role fit"];
  if (view === "transactions") return ["Player", "Pos", "OVR · POT", "Clause", "Waivers", "Trade", "Status"];
  return ["Player", "Pos", "OVR · POT", "Age", "Cap hit", "Stage", "Season"];
}

export function viewCells(player, view, deploy, attrKey = "") {
  const s = stats(player);
  const goalie = String(player?.position || "").toUpperCase() === "G";
  const money = contractRead(player);
  const clause = text(player?.contract?.clauseDisplay || player?.contract?.clause, "None");
  const growth = num(player?.growth);
  const trend = Math.abs(growth) < 0.3 ? "Holding" : growth > 0 ? "Rising" : "Slipping";
  const blank = "—";

  if (view === "attributes") {
    const shown = attrKey && !["phy", "ht", "wt"].includes(attrKey) ? attrKey : "phy";
    const v = (k) => {
      const x = attrValue(player, k);
      return x == null ? blank : String(x);
    };
    return [v(shown), goalie ? blank : v("skt"), goalie ? v("gk") : v("sht"), sizeLine(player) || blank];
  }
  if (view === "performance") {
    if (goalie) {
      return [
        s.gp || blank,
        s.wins != null ? `${s.wins}-${s.losses || 0}-${s.otl || 0}` : blank,
        s.svPct ? Number(s.svPct).toFixed(3) : blank,
        s.gaa ? Number(s.gaa).toFixed(2) : blank,
      ];
    }
    const gp = num(s.gp);
    const pts = num(s.pts);
    return [gp || blank, s.g ?? blank, s.a ?? blank, gp ? `${pts} (${(pts / gp).toFixed(2)}/g)` : pts || blank];
  }
  if (view === "financial") {
    return [
      money.cap ? `$${money.cap.toFixed(2)}M` : blank,
      money.term ? (money.term <= 1 ? "Final year" : `${money.term} yrs`) : blank,
      clause,
      money.label,
    ];
  }
  if (view === "development") {
    return [player?.age || blank, "", trend, player?.stage || blank];
  }
  if (view === "deployment") {
    return [
      deploy?.slot || "Not dressed",
      deploy?.unit || blank,
      (deploy?.special || []).slice(0, 2).join(", ") || text(player?.specialTeams, "Even strength"),
      player?.stage || blank,
    ];
  }
  if (view === "health") {
    const fatigue = num(player?.fatigue);
    return [
      text(player?.status, "Available"),
      fatigue ? `${Math.round(fatigue)}` : blank,
      moraleLine(player) || blank,
      text(player?.injury_status || player?.injuryStatus, "Healthy"),
    ];
  }
  if (view === "relationships") {
    const word = (v, hi, mid, lo) => (v == null || v === "" || !Number.isFinite(Number(v)) ? "" : Number(v) >= 70 ? hi : Number(v) >= 45 ? mid : lo);
    const trustRaw = player?.coach_trust ?? player?.coachTrust ?? player?.raw?.coach_trust ?? player?.source?.coach_trust;
    const fitRaw = player?.role_satisfaction ?? player?.roleSatisfaction ?? player?.raw?.role_satisfaction ?? player?.source?.role_satisfaction;
    const coach = text(player?.humanDossier?.trusts?.coach) || (word(trustRaw, "Trusted", "Earning it", "On a short leash") ? `${word(trustRaw, "Trusted", "Earning it", "On a short leash")} · ${Math.round(Number(trustRaw))}` : "");
    const fit = text(player?.humanDossier?.current_state?.role_satisfaction || player?.humanDossier?.state?.role_satisfaction) || (word(fitRaw, "Happy with his role", "Accepts it", "Wants more") ? `${word(fitRaw, "Happy with his role", "Accepts it", "Wants more")} · ${Math.round(Number(fitRaw))}` : "");
    return [moraleLine(player) || blank, traitLine(player) || "No standout trait", coach || blank, fit || blank];
  }
  if (view === "transactions") {
    const exempt = player?.waiver_exempt ?? player?.waiverExempt;
    const waivers = exempt === true ? "Exempt" : exempt === false ? "Needs waivers" : text(player?.waiver_status || player?.waiverStatus, "Clear");
    const trade = text(player?.tradeStabilityConcern?.label, "Available");
    return [clause, waivers, trade, text(player?.status, "Active")];
  }
  return null;
}

function playerName(players, id) {
  const row = (players || []).find((player) => String(player.id || player.player_id || player.key) === String(id));
  return row?.name || "Open";
}

export function DepthChart({ linesRoot, players, onSelect }) {
  const lines = unitLines(linesRoot?.even_strength || linesRoot?.evenStrength) || unitLines(linesRoot);
  if (!lines) {
    return (
      <div className="rreg-depth rreg-depth--empty">
        Save a lineup once and this chart uses those slots. Until then the register cannot invent a depth chart from overall.
      </div>
    );
  }
  const block = (title, rows, slots) => (
    <section className="rreg-depth__block" key={title}>
      <h3>{title}</h3>
      {rows.map((line, index) => (
        <div className="rreg-depth__line" key={line.id || index}>
          <span>{line.name || `${title} ${index + 1}`}</span>
          {slots.map((slot) => {
            const id = line.slots?.[slot];
            const name = id ? playerName(players, id) : "Open";
            return (
              <button type="button" key={slot} disabled={!id} onClick={() => id && onSelect?.(id)}>
                <small>{slot}</small>
                {name}
              </button>
            );
          })}
        </div>
      ))}
    </section>
  );
  return (
    <div className="rreg-depth">
      {block("Forwards", lines.forwards || [], ["LW", "C", "RW"])}
      {block("Defence", lines.defense || [], ["LD", "RD"])}
      {block("Goal", lines.goalies || [], ["Starter", "Backup"])}
    </div>
  );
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
        row("Term", money.term ? (money.term <= 1 ? "Final year" : `${money.term} years left`) : ""),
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

export function RosterViewBar({ value, onChange }) {
  return (
    <div className="rreg-views" role="tablist" aria-label="Roster perspective">
      {ROSTER_VIEWS.map((view) => (
        <button
          key={view.id}
          type="button"
          role="tab"
          aria-selected={value === view.id}
          className={value === view.id ? "is-active" : ""}
          onClick={() => onChange(view.id)}
        >
          {view.label}
        </button>
      ))}
    </div>
  );
}
