import React, { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { setLegacyFocus } from "../legacy/legacyApi";
import RetirementTalk, { isRetirementDecision } from "../../events/retirements/RetirementTalk";
import { useGameUI } from "../../game/GameUIContext";
import { CapPlotGameOver } from "../contracts/CapPlotRoom";
import DisasterDraftRoom from "./DisasterDraftRoom";
import FantasyDraftRoom from "./FantasyDraftRoom";
import ArbitrationRoom from "./ArbitrationRoom";
import ExpansionDraftRoom from "./ExpansionDraftRoom";
import { SCREENS } from "../../game/constants";
import { isFranchiseCinematicPopup } from "../../events/franchiseEventKinds";
import { getTeamLogoSrc, resolveFranchiseTeamLogo, toLogoUrl } from "../../utils/teamLogos";
import { claimWaiverPlayer, declineInboundTradeOffer } from "../../services/franchiseService";
import { FinderOfferCard } from "../../screens/TradeHub";
import PlayerHeadshot from "../PlayerHeadshot";

function resolveAlertTheme(pop) {
  const theme = pop.theme || pop.presentation_type || "";
  if (theme === "obituary" || pop.kind === "player_death") return "obituary";
  if (theme === "danger" || pop.legal_severity === "major" || pop.kind === "legal_trouble") {
    return "danger";
  }
  if (theme === "warning" || pop.kind === "injury") return "warning";
  if (theme === "positive") return "positive";
  if (theme === "info") return "info";
  return "neutral";
}

function isTradePopup(pop) {
  if (!pop) return false;
  if (String(pop.type || "").toLowerCase() === "trade") return true;
  if (String(pop.cause_type || "").toLowerCase().includes("trade")) return true;
  if (String(pop.event_type || "").toUpperCase().includes("TRADE")) return true;
  const teams = Array.isArray(pop.teams) ? pop.teams : [];
  return teams.some((t) => t && Array.isArray(t.acquired_assets) && t.acquired_assets.length > 0);
}

const IMPORTANT_POPUP_KINDS = new Set(["injury", "legal_trouble", "player_death", "waiver", "player_meeting", "fa_decision"]);

/** Only what the GM must know or act on interrupts the screen: injuries, suspensions,
 *  trade demands / stability / morale warnings, bargains, his own trades, and things that
 *  need an answer. Hat tricks, hot streaks, skids and goofy news stay in the feed. */
function isImportantPopup(pop, userTeamId) {
  if (!pop) return false;
  const kind = String(pop.kind || "").toLowerCase();
  if (IMPORTANT_POPUP_KINDS.has(kind) || kind === "wjc_loan_permission") return true;
  // Own-club GM alerts (suspension / return, playoff clinch, trade deadline).
  if (pop.gm_alert) return true;
  const pt = String(pop.presentation_type || "").toLowerCase();
  if (pt.startsWith("trade_") || pt.includes("stability") || pt.includes("morale")) return true;
  const actions = Array.isArray(pop.actions) ? pop.actions : [];
  if (actions.some((a) => a && String(a.id || "") === "waiver_claim")) return true;
  const text = `${pop.headline || ""} ${pop.title || ""} ${pop.event_type || ""} ${pop.cause_type || ""}`.toLowerCase();
  if (/suspen|banned|injur|trade demand|wants out|requested a trade|asked for a trade/.test(text)) return true;
  if (isTradePopup(pop)) {
    const uid = String(userTeamId || "");
    if (!uid) return true;
    const teams = Array.isArray(pop.teams) ? pop.teams : [];
    return String(pop.team_id || "") === uid || teams.some((t) => t && String(t.team_id || t.id || "") === uid);
  }
  return false;
}

function StatCard({ label, value, sub }) {
  return (
    <div className="media-alert__fact">
      <span className="media-alert__fact-label">{label}</span>
      <span className="media-alert__fact-value">{value}</span>
      {sub ? <span className="media-alert__fact-sub">{sub}</span> : null}
    </div>
  );
}

/** Free-form label/value lines. Rows with nothing to say are dropped, never shown as "—". */
function FactList({ facts }) {
  const rows = (facts || []).filter(
    (f) => f && f.value != null && String(f.value).trim() !== "" && f.value !== "—"
  );
  if (!rows.length) return null;
  return (
    <div className="media-alert__facts">
      {rows.map((f) => (
        <StatCard key={f.label} label={f.label} value={f.value} sub={f.sub} />
      ))}
    </div>
  );
}

function OvrImpactBlock({ before, after, delta, reason }) {
  if (before == null && after == null) return null;
  const d = Number(delta ?? (after != null && before != null ? after - before : 0));
  if (!d && before === after) return null;
  return (
    <div className={`media-alert__ovr ${d < 0 ? "is-neg" : d > 0 ? "is-pos" : ""}`}>
      <div className="media-alert__ovr-label">Rating Impact</div>
      <div className="media-alert__ovr-row">
        <span className="media-alert__ovr-before">{before ?? "—"}</span>
        <span className="media-alert__ovr-arrow" aria-hidden>
          {d < 0 ? "↓" : d > 0 ? "↑" : "→"}
        </span>
        <span className="media-alert__ovr-after">{after ?? "—"}</span>
      </div>
      {d ? (
        <div className="media-alert__ovr-delta">
          {d > 0 ? "+" : ""}
          {d} OVR
        </div>
      ) : null}
      {reason ? <p className="media-alert__ovr-reason">{reason}</p> : null}
    </div>
  );
}

function formatCapHit(m) {
  if (m == null || !Number.isFinite(Number(m))) return null;
  const n = Number(m);
  return `$${n.toFixed(n >= 10 ? 1 : 2)}M`;
}

function formatStat(v, digits = 0) {
  if (v == null || v === "") return "—";
  const n = Number(v);
  if (!Number.isFinite(n)) return String(v);
  return digits > 0 ? n.toFixed(digits) : String(Math.round(n));
}

function teamAbbr(team) {
  return String(team?.abbreviation || team?.team_id || "?").toUpperCase();
}

function TeamMark({ team }) {
  const abbr = teamAbbr(team);
  const src = toLogoUrl(
    getTeamLogoSrc({
      abbrev: abbr,
      team_abbrev: abbr,
      name: team?.display_name,
      team_name: team?.display_name,
    })
  );
  return src ? <img className="trade-wire__logo" src={src} alt="" /> : null;
}

function formatSvPct(v) {
  const n = Number(v);
  if (v == null || !Number.isFinite(n)) return null;
  const t = n.toFixed(3);
  return t.startsWith("0") ? t.slice(1) : t;
}

function tradeStatItems(stats) {
  const has = (v) => v != null && v !== "" && Number.isFinite(Number(v));
  const items = [];
  const add = (label, v, digits = 0) => {
    if (has(v)) items.push([label, formatStat(v, digits)]);
  };
  add("GP", stats.gp);
  if (stats.kind === "goalie") {
    add("W", stats.w);
    add("L", stats.l);
    const sv = formatSvPct(stats.sv_pct);
    if (sv) items.push(["SV%", sv]);
    add("GAA", stats.gaa, 2);
    add("SO", stats.so);
  } else {
    add("G", stats.g);
    add("A", stats.a);
    add("PTS", stats.pts);
    add("xGF%", stats.xgf_pct, 1);
    add("WAR", stats.war, 1);
  }
  return items;
}

/** One plain line of stats. Says so when there are none instead of a row of dashes. */
function TradeStatLine({ stats, fallbackLabel }) {
  const gp = Number(stats?.gp);
  const known = stats && typeof stats === "object" && Object.keys(stats).length > 0;
  const hasLine = known && (stats.source ? stats.source !== "none" : gp > 0);
  if (!hasLine) {
    const note = stats?.note || (known ? "No games played this season" : "Season stats not available");
    return <div className="trade-wire__stats-none">{note}</div>;
  }
  const label = stats.label || (fallbackLabel ? `${fallbackLabel} stats` : "");
  const suffix = stats.source === "nhl_prior" ? " · last season" : "";
  return (
    <div className="trade-wire__stats">
      {label ? (
        <span className="trade-wire__stats-label">
          {label}
          {suffix}
        </span>
      ) : null}
      {tradeStatItems(stats).map(([k, v]) => (
        <span key={k} className="trade-wire__stat-item">
          <strong>{v}</strong> {k}
        </span>
      ))}
    </div>
  );
}

function TradePlayerCard({ asset, seasonLabel }) {
  const role = asset?.role_line || [asset?.position, asset?.archetype].filter(Boolean).join(" | ");
  const cap = formatCapHit(asset?.cap_hit_m);
  const years = asset?.years_left;
  const age = asset?.age;
  const metaBits = [];
  if (age != null) metaBits.push(`Age ${age}`);
  if (cap) metaBits.push(`${cap} cap hit`);
  if (years != null) metaBits.push(`${years} year${years === 1 ? "" : "s"} left`);
  if (asset?.retained_salary) metaBits.push(`${asset.retained_salary}% retained`);

  return (
    <div className="trade-wire__player">
      <div className="trade-wire__player-line">
        <span className="trade-wire__player-name">{asset?.display_name || "Player"}</span>
        {asset?.ovr != null ? <span className="trade-wire__ovr-inline">{asset.ovr} OVR</span> : null}
      </div>
      {role ? <div className="trade-wire__player-role">{role}</div> : null}
      {metaBits.length ? <div className="trade-wire__contract">{metaBits.join(" · ")}</div> : null}
      <TradeStatLine stats={asset?.season_stats} fallbackLabel={seasonLabel} />
    </div>
  );
}

function TradePickChip({ asset }) {
  return (
    <div className="trade-wire__pick">
      <span className="trade-wire__pick-label">{asset?.display_name || "Draft Pick"}</span>
      {asset?.trade_value != null ? (
        <span className="trade-wire__pick-val"> · Trade Value {formatStat(asset.trade_value)}</span>
      ) : null}
    </div>
  );
}

function TradeSideColumn({ team, seasonLabel }) {
  const assets = Array.isArray(team?.acquired_assets) ? team.acquired_assets : [];
  const players = assets.filter((a) => String(a?.asset_type || "").toLowerCase() === "player");
  const picks = assets.filter((a) => {
    const t = String(a?.asset_type || "").toLowerCase();
    return t === "draft_pick" || t === "pick";
  });
  const other = assets.filter((a) => {
    const t = String(a?.asset_type || "").toLowerCase();
    return t !== "player" && t !== "draft_pick" && t !== "pick";
  });
  const abbr = teamAbbr(team);

  return (
    <div className="trade-wire__side">
      <div className="trade-wire__side-head">
        <TeamMark team={team} />
        <div className="trade-wire__side-title">
          <span className="trade-wire__side-name">{abbr}</span>
          <span className="trade-wire__side-receives"> receives</span>
        </div>
      </div>
      <div className="trade-wire__side-assets">
        {players.map((p, i) => (
          <TradePlayerCard key={`${p.player_id || p.display_name}-${i}`} asset={p} seasonLabel={seasonLabel} />
        ))}
        {picks.length ? (
          <div className="trade-wire__picks">
            <div className="trade-wire__picks-label">Draft picks</div>
            {picks.map((pk, i) => (
              <TradePickChip key={`${pk.pick_id || pk.display_name}-${i}`} asset={pk} />
            ))}
          </div>
        ) : null}
        {other.map((a, i) => (
          <div key={`other-${i}`} className="trade-wire__pick">
            <span className="trade-wire__pick-label">{a.display_name || "Asset"}</span>
          </div>
        ))}
        {!players.length && !picks.length && !other.length ? (
          <div className="trade-wire__empty">No assets listed</div>
        ) : null}
      </div>
    </div>
  );
}

function TradeValueBar({ leftTeam, rightTeam, leftValue, rightValue }) {
  const left = Number(leftValue);
  const right = Number(rightValue);
  const hasLeft = Number.isFinite(left);
  const hasRight = Number.isFinite(right);
  if (!hasLeft && !hasRight) return null;
  const l = hasLeft ? Math.max(0, left) : 0;
  const r = hasRight ? Math.max(0, right) : 0;
  const total = l + r || 1;
  const leftPct = Math.round((l / total) * 100);

  return (
    <section className="trade-wire__value">
      <div className="trade-wire__section-label">Trade value</div>
      <div className="trade-wire__value-row">
        <div className="trade-wire__value-end">
          <span className="trade-wire__abbr">{teamAbbr(leftTeam)}</span>
          <strong>{hasLeft ? formatStat(left) : "—"}</strong>
        </div>
        <div className="trade-wire__value-track" aria-hidden>
          <div className="trade-wire__value-fill is-left" style={{ width: `${leftPct}%` }} />
          <div className="trade-wire__value-fill is-right" style={{ width: `${100 - leftPct}%` }} />
        </div>
        <div className="trade-wire__value-end is-right">
          <strong>{hasRight ? formatStat(right) : "—"}</strong>
          <span className="trade-wire__abbr">{teamAbbr(rightTeam)}</span>
        </div>
      </div>
    </section>
  );
}

function rewriteTradeSummary(raw, left, right) {
  const leftAbbr = String(left?.abbreviation || left?.team_id || "").toUpperCase();
  const rightAbbr = String(right?.abbreviation || right?.team_id || "").toUpperCase();
  const leftId = String(left?.team_id || "");
  const rightId = String(right?.team_id || "");
  let text = String(raw || "").trim();
  if (!text) {
    return `${leftAbbr || "Team"} completes a league trade with ${rightAbbr || "partner"}.`;
  }
  // Replace bare numeric club ids with abbreviations when present.
  if (leftId && leftAbbr && leftId !== leftAbbr) {
    text = text.replace(new RegExp(`\\b${leftId}\\b`, "g"), leftAbbr);
  }
  if (rightId && rightAbbr && rightId !== rightAbbr) {
    text = text.replace(new RegExp(`\\b${rightId}\\b`, "g"), rightAbbr);
  }
  return text;
}

function TradeWireBody({ pop, onDismiss, onDismissAllTrades, onAction, queuedTradeCount = 0 }) {
  const teams = (Array.isArray(pop.teams) ? pop.teams : []).filter(
    (t) => t && Array.isArray(t.acquired_assets)
  );
  const left = teams[0] || { abbreviation: pop.team_abbrev || pop.team_id, acquired_assets: [] };
  const right = teams[1] || { abbreviation: pop.from_team_id, acquired_assets: [] };
  const tv = pop.trade_value || {};
  const leftValue = tv.left_value ?? left.trade_value;
  const rightValue = tv.right_value ?? right.trade_value;
  const summary = rewriteTradeSummary(
    pop.summary || pop.details || "",
    left,
    right
  );
  const reasoning = pop.reason_text || pop.cause || pop.story_report || pop.effect_summary || "";
  const tradeType = pop.trade_type_label || String(pop.trade_category || "League Trade").replace(/_/g, " ");
  const seasonLabel = pop.season_label || "";
  const isRumor = /rumou?r/i.test(
    `${pop.trade_category || ""} ${pop.cause_type || ""} ${pop.knowledge_type || ""} ${pop.category || ""}`
  );

  return (
    <div className="trade-wire">
      <div className="trade-wire__source-row">
        <div className="trade-wire__source-copy">
          <p className="trade-wire__source">
            {pop.source_label || "League Trade Wire"}
            {pop.calendar_iso ? <span className="trade-wire__date"> · {pop.calendar_iso}</span> : null}
          </p>
        </div>
        <button type="button" className="trade-wire__close" onClick={onDismiss} aria-label="Close">
          ×
        </button>
      </div>

      <h3 className="trade-wire__title">{isRumor ? "Trade rumor" : "Trade completed"}</h3>
      <p className="trade-wire__summary">{summary}</p>

      <div className="trade-wire__exchange">
        <TradeSideColumn team={left} seasonLabel={seasonLabel} />
        <TradeSideColumn team={right} seasonLabel={seasonLabel} />
      </div>

      <TradeValueBar leftTeam={left} rightTeam={right} leftValue={leftValue} rightValue={rightValue} />

      <section className="trade-wire__reason">
        <div className="trade-wire__reason-meta">
          <span className="trade-wire__section-label">Trade type</span>
          <span className="trade-wire__type-text">{tradeType}</span>
        </div>
        <div className="trade-wire__reason-body">
          <div className="trade-wire__section-label">Reasoning</div>
          <p>{reasoning || "Roster management trade."}</p>
        </div>
      </section>

      <div className="trade-wire__foot">
        <button type="button" className="trade-wire__btn" onClick={() => onAction({ id: "tradehub" })}>
          View Trade
        </button>
        <button type="button" className="trade-wire__btn" onClick={() => onAction({ id: "storylines" })}>
          Open Storylines
        </button>
        {queuedTradeCount > 1 && typeof onDismissAllTrades === "function" ? (
          <button
            type="button"
            className="trade-wire__btn trade-wire__btn--clear"
            onClick={onDismissAllTrades}
            title="Clear every queued trade alert"
          >
            Clear all trades ({queuedTradeCount})
          </button>
        ) : null}
        <button type="button" className="trade-wire__btn is-primary" onClick={onDismiss}>
          Continue
        </button>
      </div>
    </div>
  );
}

function popTeam(pop) {
  const c = pop.player_card || {};
  const abbr = String(c.team_abbr || pop.team_abbrev || pop.team_abbr || "").toUpperCase();
  const name = c.team_name || pop.team_name || "";
  const logo =
    resolveFranchiseTeamLogo({ team_id: c.team_id || pop.team_id, team_name: name, name, team_abbrev: abbr, abbrev: abbr }, name) ||
    (abbr ? toLogoUrl(getTeamLogoSrc(abbr)) : "") ||
    "";
  return { abbr, name, logo };
}

const pctTone = (p) => (p >= 80 ? "elite" : p >= 60 ? "good" : p >= 40 ? "avg" : p >= 20 ? "low" : "poor");

/** Hero: photo, who he is, his club's logo and the three numbers that matter (OVR, POT, trade value). */
function AlertIdentity({ pop }) {
  const c = pop.player_card || {};
  const ovr = Number(pop.player_overall || pop.overall || 0);
  const pot = Number(pop.player_potential || pop.potential || 0);
  const name = pop.player_name;
  const team = popTeam(pop);
  if (!name && !team.name && !team.abbr) return null;
  const pos = c.position || pop.player_position || pop.position || "";
  const age = c.age ?? pop.player_age;
  const meta = [pos, age ? `Age ${age}` : null, c.shoots ? `Shoots ${c.shoots}` : null, c.archetype || null].filter(Boolean);
  const tv = c.trade_value;
  return (
    <div className="pa-hero">
      {name ? (
        <div className="pa-hero__face">
          <PlayerHeadshot
            player={{ ...pop, name, id: pop.player_id, position: pos, overall: ovr || undefined, potential: pot || undefined }}
            size="lg"
            preferPhoto
            showFlag={false}
          />
        </div>
      ) : null}
      <div className="pa-hero__who">
        {name ? <b className="pa-hero__name">{name}</b> : null}
        {meta.length ? <span className="pa-hero__meta">{meta.join(" · ")}</span> : null}
        {team.name || team.abbr ? (
          <span className="pa-hero__team">
            <span>{team.name || team.abbr}</span>
          </span>
        ) : null}
      </div>
      {team.logo ? (
        <div className="pa-hero__logo" title={team.name || team.abbr}>
          <img src={team.logo} alt={team.name || team.abbr || ""} />
        </div>
      ) : null}
      <div className="pa-hero__nums">
        {ovr > 0 ? (
          <div className="pa-num is-ovr">
            <b>{Math.round(ovr)}</b>
            <small>OVR</small>
          </div>
        ) : null}
        {pot > 0 ? (
          <div className="pa-num is-pot">
            <b>{Math.round(pot)}</b>
            <small>POT</small>
          </div>
        ) : null}
        {tv != null ? (
          <div className="pa-num is-tv" title={c.value_tier ? `Trade value tier: ${c.value_tier}` : "Trade value"}>
            <b>{formatStat(tv)}</b>
            <small>Trade value</small>
          </div>
        ) : null}
      </div>
    </div>
  );
}

/* 8x8 pixel icons (Double Dash style), drawn as crisp SVG squares. Letters pick the colour. */
const PX_COLORS = { k: "#071233", y: "#ffd23a", o: "#ff8a1f", w: "#ffffff", b: "#9fd8ff", g: "#9be564", r: "#ff4f8b", c: "#ffe7c4", n: "#8a5a20" };
const PX_ICONS = {
  claim: ["..kkkk..", ".kcyyck.", ".kcccck.", ".kckkck.", ".kcccck.", ".kckkck.", ".kcccck.", ".kkkkkk."],
  clock: ["..kkkk..", ".kwwwwk.", "kwwkwwwk", "kwwkwwwk", "kwwkkkwk", "kwwwwwwk", ".kwwwwk.", "..kkkk.."],
  cash: ["...kk...", ".kkggkk.", "kggkkggk", "kggkgggk", ".kggkgk.", "kgggkggk", ".kkggkk.", "...kk..."],
  depth: ["kkkkkkkk", "kbbbbbbk", "kkkkkkkk", "kyyyyy.k", "kkkkkkkk", "kbbb...k", "kkkkkkkk", "........"],
  stick: [".....kk.", ".....kn.", "....kn..", "....kn..", "...kn...", "..kn....", "kkkn....", "kkkk...."],
  chart: ["......k.", ".....kr.", "...k.kr.", "..ko.kr.", ".kyokr..", "kyyokr..", "kkkkkkkk", "........"],
  star: ["...kk...", "...yy...", "kkyyyykk", ".kyyyyk.", "..kyyk..", ".kyykyk.", ".kyk.kyk", "........"],
  muscle: ["..kk....", ".kook...", ".kook...", "kooookk.", "koooooo.", "kooooook", ".kooooo.", "..kkkk.."],
  puck: ["........", "..kkkk..", ".kwwwwk.", "kkkkkkkk", "kkkkkkkk", ".kkkkkk.", "........", "........"],
};
function PixelIcon({ name, size = 22 }) {
  const rows = PX_ICONS[name] || PX_ICONS.puck;
  const cells = [];
  rows.forEach((row, y) =>
    String(row)
      .slice(0, 8)
      .split("")
      .forEach((ch, x) => {
        if (PX_COLORS[ch]) cells.push(<rect key={`${x}-${y}`} x={x} y={y} width="1.02" height="1.02" fill={PX_COLORS[ch]} />);
      })
  );
  return (
    <svg className="pa-px" width={size} height={size} viewBox="0 0 8 8" shapeRendering="crispEdges" aria-hidden="true">
      {cells}
    </svg>
  );
}

function seasonLine(st) {
  if (!st || !(Number(st.gp) > 0) || st.source === "none") return [];
  const goalie = st.kind === "goalie";
  const sv = st.sv_pct != null ? (Number(st.sv_pct) > 1 ? Number(st.sv_pct) / 100 : Number(st.sv_pct)).toFixed(3).replace(/^0/, "") : null;
  const rows = goalie
    ? [["GP", st.gp], ["W", st.w], ["L", st.l], ["SV%", sv], ["GAA", st.gaa != null ? Number(st.gaa).toFixed(2) : null], ["SO", st.so]]
    : [["GP", st.gp], ["G", st.g], ["A", st.a], ["PTS", st.pts], ["P/GP", Number(st.gp) > 0 && st.pts != null ? (Number(st.pts) / Number(st.gp)).toFixed(2) : null], ["+/-", st.plus_minus != null ? (Number(st.plus_minus) > 0 ? `+${st.plus_minus}` : st.plus_minus) : null], ["xGF%", st.xgf_pct != null ? Number(st.xgf_pct).toFixed(1) : null], ["WAR", st.war != null ? Number(st.war).toFixed(1) : null]];
  return rows.filter(([, v]) => v != null && v !== "");
}

function Sec({ icon, title, sub, tone = "", children }) {
  return (
    <section className={`pa-sec ${tone ? `pa-sec--${tone}` : ""}`}>
      <h4>
        <PixelIcon name={icon} />
        <span>{title}</span>
        {sub ? <em>{sub}</em> : null}
      </h4>
      {children}
    </section>
  );
}

/** This season (and last), league percentiles at his position, skills, contract and value. Only what the save knows. */
function PlayerCardSections({ card }) {
  if (!card || typeof card !== "object") return null;
  const st = card.season || {};
  const cur = seasonLine(st);
  const last = seasonLine(card.last_season ? { ...card.last_season, source: "prior" } : null);
  const pcts = Array.isArray(card.percentiles) ? card.percentiles : [];
  const pool = card.percentile_pool || {};
  const money = [
    card.cap_hit_m != null ? ["Cap hit", `$${Number(card.cap_hit_m).toFixed(2)}M`] : null,
    card.years_left != null ? ["Term left", `${card.years_left} ${card.years_left === 1 ? "year" : "years"}`] : null,
    card.trade_value != null ? ["Trade value", formatStat(card.trade_value)] : null,
    card.value_tier ? ["Value tier", card.value_tier] : null,
  ].filter(Boolean);
  const skills = Array.isArray(card.skills) ? card.skills : [];
  const wv = card.waiver || null;
  const fit = card.depth_fit || null;
  const career = card.career && Number(card.career.gp) > 0 ? card.career : null;
  const ranked = [...skills].sort((x, y) => y.value - x.value);
  const read = { best: ranked.slice(0, 2), worst: ranked.length > 3 ? ranked.slice(-2).reverse() : [] };
  if (!cur.length && !last.length && !pcts.length && !money.length && !skills.length && !wv) return null;
  const statBlock = (rows) => (
    <div className="pa-line">
      {rows.map(([k, v]) => (
        <div key={k}>
          <b>{v}</b>
          <small>{k}</small>
        </div>
      ))}
    </div>
  );
  return (
    <div className="pa-card">
      <div className="pa-col">
        {wv || fit ? (
          <Sec icon="claim" title={wv ? "Waiver claim" : "Fit on your roster"} tone="deal">
            <div className="pa-money">
              {wv?.claim_priority ? (
                <div className={wv.claim_priority <= 8 ? "is-good" : wv.claim_priority >= 24 ? "is-bad" : ""}>
                  <small>Your claim priority</small>
                  <b>
                    #{wv.claim_priority}
                    <em> of {wv.claim_teams}</em>
                  </b>
                </div>
              ) : null}
              {wv ? (
                <div>
                  <small>Claims close</small>
                  <b>{wv.days_left <= 0 ? "Today" : wv.days_left === 1 ? "In 1 day" : `In ${wv.days_left} days`}</b>
                </div>
              ) : null}
              {wv?.user_cap_space_m != null ? (
                <div className={wv.fits_cap ? "is-good" : "is-bad"}>
                  <small>Your cap space</small>
                  <b>
                    ${Number(wv.user_cap_space_m).toFixed(2)}M<em>{wv.fits_cap ? " · fits" : " · won't fit"}</em>
                  </b>
                </div>
              ) : null}
              {fit ? (
                <div className={fit.rank <= Math.ceil(fit.of / 3) ? "is-good" : ""}>
                  <small>On your depth chart</small>
                  <b>
                    #{fit.rank}
                    <em> of {fit.of} {fit.group}</em>
                  </b>
                </div>
              ) : null}
            </div>
          </Sec>
        ) : null}
        {cur.length ? (
          <Sec icon="stick" title={st.source === "nhl_prior" ? `Last season · ${st.label || ""}` : `This season · ${st.label || ""}`}>
            {statBlock(cur)}
          </Sec>
        ) : (
          <Sec icon="stick" title="This season">
            <p className="pa-note">{st.note || "No games played yet this season."}</p>
          </Sec>
        )}
        {last.length ? (
          <Sec icon="clock" title={`Last season · ${card.last_season.label || ""}`}>
            {statBlock(last)}
          </Sec>
        ) : null}
        {career ? (
          <Sec icon="star" title="NHL career" sub={`${career.seasons} ${career.seasons === 1 ? "season" : "seasons"}`}>
            {statBlock(
              (career.w != null
                ? [["GP", career.gp], ["W", career.w], ["SO", career.so]]
                : [["GP", career.gp], ["G", career.g], ["A", career.a], ["PTS", career.pts], ["P/GP", career.gp ? (career.pts / career.gp).toFixed(2) : null]]
              ).filter(([, v]) => v != null)
            )}
          </Sec>
        ) : null}
        {read.best.length ? (
          <Sec icon="puck" title="Scouting read">
            <div className="pa-read">
              <div className="is-up">
                <small>Strengths</small>
                {read.best.map((k) => (
                  <span key={k.key}>▲ {String(k.key).replace(/_/g, " ")} <b>{k.value}</b></span>
                ))}
              </div>
              <div className="is-down">
                <small>Watch out for</small>
                {read.worst.map((k) => (
                  <span key={k.key}>▼ {String(k.key).replace(/_/g, " ")} <b>{k.value}</b></span>
                ))}
              </div>
            </div>
          </Sec>
        ) : null}
      </div>
      <div className="pa-col">
        <Sec
          icon="chart"
          title="League analytics"
          sub={pcts.length ? `percentile vs ${pool.n || ""} ${pool.group || "players"}${pool.season ? ` · ${pool.season}` : ""}${pool.min_gp ? ` · ${pool.min_gp}+ GP` : ""}` : ""}
        >
          {pcts.length ? (
            <ul className="pa-pcts">
              {pcts.map((p) => (
                <li key={p.key} className={`is-${pctTone(p.pct)}`}>
                  <span className="pa-pcts__label">{p.label}</span>
                  <span className="pa-pcts__val">{p.value}</span>
                  <span className="pa-pcts__bar" aria-hidden="true">
                    <i style={{ width: `${Math.max(3, p.pct)}%` }} />
                  </span>
                  <b className="pa-pcts__pct">
                    {p.pct}
                    <small>th</small>
                  </b>
                </li>
              ))}
            </ul>
          ) : (
            <p className="pa-note">Percentiles appear once enough of the league has played a few games.</p>
          )}
        </Sec>
        {money.length ? (
          <Sec icon="cash" title="Contract & value">
            <div className="pa-money">
              {money.map(([k, v]) => (
                <div key={k}>
                  <small>{k}</small>
                  <b>{v}</b>
                </div>
              ))}
            </div>
          </Sec>
        ) : null}
        {skills.length ? (
          <Sec icon="muscle" title="Skill profile">
            <ul className="pa-skills">
              {skills.map((k) => (
                <li key={k.key} className={`is-${k.value >= 82 ? "elite" : k.value >= 75 ? "good" : k.value >= 68 ? "avg" : "low"}`}>
                  <span>{String(k.key).replace(/_/g, " ")}</span>
                  <i aria-hidden="true">
                    <em style={{ width: `${Math.max(4, Math.min(100, ((k.value - 40) / 55) * 100))}%` }} />
                  </i>
                  <b>{k.value}</b>
                </li>
              ))}
            </ul>
          </Sec>
        ) : null}
      </div>
    </div>
  );
}

function MediaAlertShell({ pop, children, onDismiss, onAction, actions = [], queueCount = 0 }) {
  const theme = resolveAlertTheme(pop);
  const source = pop.source_label || pop.title || "League Update";
  const day = /^\d{4}-\d{2}-\d{2}/.test(String(pop.calendar_iso || ""))
    ? new Date(`${String(pop.calendar_iso).slice(0, 10)}T12:00:00`).toLocaleDateString("en-US", { month: "short", day: "numeric" })
    : "";
  // The news comes first. The player card stays open only when it is what the GM decides on (a claim).
  const cardOpen = !pop.waiver_result && Boolean(pop.player_card?.waiver || pop.kind === "waiver");
  const card = pop.player_card && (pop.player_card.age || pop.player_card.season || pop.player_card.waiver) ? <PlayerCardSections card={pop.player_card} /> : null;

  return (
    <div className={`media-alert media-alert--${theme} media-alert--v2 media-alert--free`}>
      <div className="media-alert__dateline">
        <span className="media-alert__source">{source}</span>
        {day ? <span className="media-alert__dateline-part">{day}</span> : null}
        <button type="button" className="media-alert__close" onClick={onDismiss} aria-label="Dismiss alert">
          ×
        </button>
      </div>

      <div className="media-alert__hero-text">
        <h3 className="media-alert__headline dd-title" id="showcase-popup-title">
          {pop.headline || pop.title || "Update"}
        </h3>
      </div>

      {pop.trade_offer ? null : <AlertIdentity pop={pop} />}

      <div className="media-alert__body-scroll">
        {cardOpen ? card : null}
        {false && pop.player_id && (!pop.player_card || Array.isArray(pop.player_card._errors)) ? (
          <p className="pa-diag">
            {!pop.player_card
              ? "Player card not sent by the server (restart the API with start_api.ps1)."
              : `Player card partly failed: ${pop.player_card._errors.join(" | ")}`}
          </p>
        ) : null}
        {children}
        {card && !cardOpen ? (
          <details className="media-alert__more">
            <summary>His season, skills and contract</summary>
            {card}
          </details>
        ) : null}
      </div>

      {actions.length ? (
        <div className="media-alert__actions">
          {actions.map((act) => (
            <button
              key={act.id}
              type="button"
              className={`media-alert__action dd-btn ${act.primary ? "is-primary" : "dd-btn--secondary"}`}
              onClick={() => onAction(act)}
            >
              {act.label}
            </button>
          ))}
        </div>
      ) : null}

      <div className="media-alert__foot">
        <button type="button" className="media-alert__continue is-primary dd-btn" onClick={onDismiss}>
          Continue
        </button>
      </div>
    </div>
  );
}

function plaqueDate(iso) {
  const m = /^(\d{4})-(\d{2})-(\d{2})/.exec(String(iso || ""));
  if (!m) return "";
  const months = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
  return `${months[Number(m[2]) - 1] || ""} ${Number(m[3])}, ${m[1]}`;
}

/** Memorial plaque shown the moment a player dies, before any club decision about him. */
function ObituaryBody({ pop, onDismiss }) {
  const car = pop.career || {};
  const fam = pop.family || {};
  const died = plaqueDate(pop.died_on);
  const age = pop.player_age != null && pop.player_age !== "" ? Number(pop.player_age) : null;
  const birthYear = age != null && /^\d{4}/.test(String(pop.died_on || "")) ? Number(String(pop.died_on).slice(0, 4)) - age : null;
  const meta = [pop.player_position, pop.team_name, pop.hometown || pop.player_country].filter(Boolean);
  const stats = [
    ["Games", car.gp],
    ["Goals", car.g],
    ["Assists", car.a],
    ["Points", car.pts],
    ["Seasons", car.seasons],
  ].filter(([, v]) => v != null && v !== "" && Number(v) > 0);
  const tributes = (Array.isArray(pop.tributes) ? pop.tributes : []).slice(0, 2);
  const plan = [
    ...(Array.isArray(pop.mourning_plan) ? pop.mourning_plan : []),
    pop.insurance_note || null,
  ].filter(Boolean);
  return (
    <div className="plaque" role="document">
      <div className="plaque__plate">
        <span className="plaque__rivet is-tl" aria-hidden />
        <span className="plaque__rivet is-tr" aria-hidden />
        <span className="plaque__rivet is-bl" aria-hidden />
        <span className="plaque__rivet is-br" aria-hidden />

        <p className="plaque__kicker">
          In memoriam
          {pop.suspicious ? <span className="plaque__flag">Under investigation</span> : null}
        </p>
        <h3 className="plaque__name" id="showcase-popup-title">{pop.player_name || "A player"}</h3>
        <p className="plaque__dates">
          {pop.jersey_number ? <span>No. {pop.jersey_number}</span> : null}
          {birthYear ? <span>{birthYear} &ndash; {String(pop.died_on).slice(0, 4)}</span> : age != null ? <span>Age {age}</span> : null}
          {died ? <span>Died {died}</span> : null}
        </p>
        {meta.length ? <p className="plaque__meta">{meta.join("  \u00b7  ")}</p> : null}
        <div className="plaque__rule" aria-hidden><i /></div>

        <section className="plaque__sec">
          <span className="plaque__lab">What happened</span>
          <p className="plaque__lead">{pop.cause_story || pop.summary || `${pop.player_name || "He"} has died.`}</p>
          {pop.reform_note ? <p className="plaque__small">{pop.reform_note}</p> : null}
        </section>

        <div className="plaque__cols">
          <section className="plaque__sec">
            <span className="plaque__lab">He leaves behind</span>
            <p className="plaque__body">{pop.survived_by || "His family and the room."}</p>
            {fam.hometown ? <p className="plaque__small">Laid to rest in {fam.hometown}{fam.country && fam.country !== fam.hometown ? `, ${fam.country}` : ""}.</p> : null}
          </section>
          <section className="plaque__sec">
            <span className="plaque__lab">His career</span>
            {stats.length ? (
              <div className="plaque__stats">
                {stats.map(([k, v]) => (
                  <span key={k}><b>{v}</b><small>{k}</small></span>
                ))}
              </div>
            ) : (
              <p className="plaque__body">He was just getting started.</p>
            )}
            {car.awards && car.awards.length ? <p className="plaque__small">Honours: {car.awards.join(", ")}</p> : null}
            {car.teams && car.teams.length ? <p className="plaque__small">Clubs: {car.teams.join(" \u00b7 ")}</p> : null}
          </section>
        </div>

        {tributes.length ? (
          <div className="plaque__tributes">
            {tributes.map((t, i) => (
              <blockquote key={i}>
                <p>&ldquo;{t.text}&rdquo;</p>
                <cite>{t.who}{t.role ? `, ${t.role.toLowerCase()}` : ""}</cite>
              </blockquote>
            ))}
          </div>
        ) : null}

        {plan.length ? (
          <section className="plaque__sec plaque__next">
            <span className="plaque__lab">What happens now</span>
            <ul>
              {plan.map((x) => <li key={x}>{x}</li>)}
            </ul>
          </section>
        ) : null}

        <div className="plaque__foot">
          {pop.is_user_team ? <p>Next, the club decides how to honour him and how to look after the room.</p> : <span />}
          <button type="button" className="plaque__ack" onClick={onDismiss}>Pay respects</button>
        </div>
      </div>
    </div>
  );
}

/* Inbound trade call: the full offer card (both sides, age, contract, season line,
   WAR, value bars, balance and cap change), not a one-line summary. */
/** Scales its content down until it fits the viewport, so the trade call never scrolls. */
function FitToScreen({ children }) {
  const outer = useRef(null);
  const inner = useRef(null);
  const [fit, setFit] = useState({ scale: 1, h: null });
  useLayoutEffect(() => {
    const o = outer.current;
    const i = inner.current;
    if (!o || !i) return undefined;
    const measure = () => {
      const natural = i.offsetHeight; // transforms don't change layout, so this is the unscaled height
      const top = o.getBoundingClientRect().top;
      const avail = window.innerHeight - Math.max(0, top) - 24;
      const scale = Math.max(0.5, Math.min(1, avail / Math.max(1, natural)));
      setFit((f) => (Math.abs(f.scale - scale) < 0.005 && f.h === Math.ceil(natural * scale) ? f : { scale, h: Math.ceil(natural * scale) }));
    };
    measure();
    const ro = typeof ResizeObserver !== "undefined" ? new ResizeObserver(measure) : null;
    ro?.observe(i);
    window.addEventListener("resize", measure);
    return () => {
      ro?.disconnect();
      window.removeEventListener("resize", measure);
    };
  }, []);
  return (
    <div ref={outer} className="kd-fit" style={{ height: fit.h != null ? `${fit.h}px` : undefined, overflow: "hidden" }}>
      <div ref={inner} style={{ transform: `scale(${fit.scale})`, transformOrigin: "top left", width: `${100 / fit.scale}%` }}>
        {children}
      </div>
    </div>
  );
}

function TradeCallBody({ pop, onDismiss, queueCount = 0 }) {
  const { franchiseState, setScreen, setPendingTradeSeed, openScreenAfterSim, cancelSimResume } = useGameUI();
  const offer = pop.trade_offer || {};
  const [busy, setBusy] = useState(false);
  const today = Number(franchiseState?.calendar_cursor ?? franchiseState?.calendar_idx);
  const daysLeft = Number.isFinite(today) && offer.expires_day != null ? Math.max(0, Number(offer.expires_day) - today) : null;
  const team = { id: offer.partner_team_id, name: offer.partner_name, abbr: pop.team_abbr };
  const load = () => {
    setPendingTradeSeed?.({ partnerId: String(offer.partner_team_id || ""), inboundOffer: offer });
    // Opening the desk ends a paused bulk sim. Cancel the resume BEFORE closing the alert:
    // closing the last alert is "Continue", which restarted the sim behind the Trade Desk.
    cancelSimResume?.();
    onDismiss();
    // Mid-sim: finish today's games first, then open the desk with the offer loaded.
    if (openScreenAfterSim) openScreenAfterSim(SCREENS.TRADE, `Stopping after today's games to open the ${team.name || "trade"} call…`);
    else setScreen?.(SCREENS.TRADE);
  };
  const decline = () => {
    // Close right away. Waiting on the server first (it saves the whole game) left the
    // button looking dead for seconds, and a stale/expired call never closed at all if the
    // request failed. The server drops the offer and its popup; an expired call just closes.
    if (busy) return;
    setBusy(true);
    const id = offer.offer_id;
    if (id) {
      Promise.resolve()
        .then(() => declineInboundTradeOffer(id))
        .catch(() => {
          /* already gone: nothing to decline */
        });
    }
    onDismiss();
  };
  return (
    <MediaAlertShell pop={pop} onDismiss={onDismiss} onAction={() => {}} actions={[]} queueCount={queueCount}>
      <div className="kd-root kd-popup-offer">
        <FitToScreen>
          <FinderOfferCard
            offer={offer}
            team={team}
            onLoad={load}
            onDecline={decline}
            callInfo={{ daysLeft }}
          />
        </FitToScreen>
      </div>
    </MediaAlertShell>
  );
}

/** Weekly report: your week, the room, next week, and the league. */
function WeeklyReportBody({ pop, onDismiss, onAction, queueCount = 0 }) {
  const r = pop.weekly_report || {};
  const you = r.you || {};
  const st = you.standing || null;
  const room = r.room || {};
  const lg = r.league || {};
  const arr = (x) => (Array.isArray(x) ? x : []);
  const ord = (n) => `${n}${n === 1 ? "st" : n === 2 ? "nd" : n === 3 ? "rd" : "th"}`;
  return (
    <MediaAlertShell pop={pop} onDismiss={onDismiss} onAction={onAction} actions={pop.actions || []} queueCount={queueCount}>
      <div className="wkr">
        <div className="wkr-tiles">
          <div className="wkr-tile is-yellow"><small>Week</small><b>{you.record || "No games"}</b></div>
          <div className="wkr-tile"><small>Goals</small><b>{you.gf ?? 0}–{you.ga ?? 0}</b></div>
          {st ? <div className="wkr-tile is-sky"><small>{st.conference || "Conference"}</small><b>{ord(st.rank)}</b></div> : null}
          {st ? <div className="wkr-tile"><small>Points</small><b>{st.pts}</b><em>{st.pace}-pt pace</em></div> : null}
          {st && st.cut_gap != null ? (
            <div className={`wkr-tile ${st.cut_gap >= 0 ? "is-lime" : "is-coral"}`}>
              <small>vs 8th</small><b>{st.cut_gap >= 0 ? `+${st.cut_gap}` : st.cut_gap}</b>
            </div>
          ) : null}
          {room.avg != null ? (
            <div className={`wkr-tile ${room.avg >= 60 ? "is-lime" : room.avg < 48 ? "is-coral" : ""}`}>
              <small>Room mood</small><b>{room.avg}</b>
              {room.change != null && room.change !== 0 ? <em>{room.change > 0 ? `▲ ${room.change}` : `▼ ${Math.abs(room.change)}`}</em> : null}
            </div>
          ) : null}
        </div>

        <div className="wkr-grid">
          {arr(you.games).length ? (
            <section className="wkr-card">
              <h4>Results</h4>
              <ul className="wkr-games">
                {arr(you.games).map((g, i) => (
                  <li key={i} className={`is-${String(g.result || "").startsWith("W") ? "w" : String(g.result || "").startsWith("OTL") ? "otl" : "l"}`}>
                    <span>{g.iso ? g.iso.slice(5) : ""}</span>
                    <b>{g.home ? "vs" : "@"} {g.opp}</b>
                    <i>{g.score}</i>
                    <em>{g.result}</em>
                  </li>
                ))}
              </ul>
            </section>
          ) : null}

          {arr(you.stars).length || arr(you.goalies).length ? (
            <section className="wkr-card">
              <h4>Who carried you</h4>
              <ul className="wkr-list">
                {arr(you.stars).map((p, i) => (
                  <li key={`s${i}`}><span className="wkr-rank">{i + 1}</span><b>{p.name}</b><small>{p.line}</small></li>
                ))}
                {arr(you.goalies).map((g, i) => (
                  <li key={`g${i}`}><span className="wkr-rank is-g">G</span><b>{g.name}</b><small>{g.line}</small></li>
                ))}
              </ul>
            </section>
          ) : null}

          {arr(you.cold).length || arr(room.unhappy).length || arr(r.injuries).length ? (
            <section className="wkr-card is-warn">
              <h4>Watch list</h4>
              <ul className="wkr-list">
                {arr(you.cold).map((p, i) => (
                  <li key={`c${i}`}><span className="wkr-tag">Cold</span><b>{p.name}</b><small>{p.line}</small></li>
                ))}
                {arr(room.unhappy).map((t, i) => (
                  <li key={`u${i}`}><span className="wkr-tag is-coral">Unhappy</span><b>{t}</b></li>
                ))}
                {arr(r.injuries).map((t, i) => (
                  <li key={`i${i}`}><span className="wkr-tag is-coral">Hurt</span><b>{t}</b></li>
                ))}
              </ul>
            </section>
          ) : null}

          {arr(r.next_week).length ? (
            <section className="wkr-card">
              <h4>Next 7 days</h4>
              <ul className="wkr-games is-next">
                {arr(r.next_week).map((g, i) => (
                  <li key={i}><span>{g.iso ? g.iso.slice(5) : ""}</span><b>{g.home ? "vs" : "@"} {g.opp}</b></li>
                ))}
              </ul>
            </section>
          ) : null}

          {arr(lg.moves).length ? (
            <section className="wkr-card is-wide">
              <h4>Around the league</h4>
              <ul className="wkr-list is-plain">
                {arr(lg.moves).map((t, i) => <li key={i}>{t}</li>)}
              </ul>
            </section>
          ) : null}

          {arr(lg.top3).length || Object.keys(lg.leaders || {}).length ? (
            <section className="wkr-card is-wide">
              <h4>Races</h4>
              <div className="wkr-races">
                {arr(lg.top3).length ? (
                  <div>
                    <small>Top of the league</small>
                    {arr(lg.top3).map((t, i) => <p key={i}><b>{i + 1}.</b> {t.name} <em>{t.pts} pts</em></p>)}
                  </div>
                ) : null}
                {Object.entries(lg.leaders || {}).map(([label, rows]) => (
                  <div key={label}>
                    <small>{label}</small>
                    {arr(rows).map((t, i) => <p key={i}><b>{i + 1}.</b> {t.name} <span>{t.team}</span> <em>{t.value}</em></p>)}
                  </div>
                ))}
              </div>
            </section>
          ) : null}
        </div>
      </div>
    </MediaAlertShell>
  );
}

function StorylineBody({ pop, onDismiss, onDismissAllTrades, onAction, queuedTradeCount = 0, queueCount = 0 }) {
  if (pop.weekly_report) {
    return <WeeklyReportBody pop={pop} onDismiss={onDismiss} onAction={onAction} queueCount={queueCount} />;
  }
  if (pop.trade_offer && Array.isArray(pop.trade_offer.user_gets)) {
    return <TradeCallBody pop={pop} onDismiss={onDismiss} queueCount={queueCount} />;
  }
  if (isTradePopup(pop) && !pop.trade_demand) {
    return (
      <TradeWireBody
        pop={pop}
        onDismiss={onDismiss}
        onDismissAllTrades={onDismissAllTrades}
        onAction={onAction}
        queuedTradeCount={queuedTradeCount}
      />
    );
  }

  const demand = pop.trade_demand || null;
  const storyText =
    pop.body ||
    (pop.summary && pop.summary !== pop.headline ? pop.summary : "") ||
    pop.story_report ||
    pop.headline ||
    pop.description ||
    pop.storyline_text ||
    "";
  const impactText = pop.franchise_impact || pop.effect_summary || "";
  const hasGames = Number(pop.games_remaining) > 0;
  const sourceLabel =
    pop.source_label ||
    (demand ? "Player Trade Demand" : null) ||
    pop.title ||
    "Team Report";

  const stats = [
    { label: "Player", value: pop.player_name ? null : pop.culprit_player_name || null },
    {
      label: "Status",
      value: demand
        ? demand.disruptor
          ? "Locker-room disruptor"
          : "Trade demand"
        : pop.kind === "waiver"
          ? pop.waiver_result?.status_label || "On waivers"
          : hasGames && !Array.isArray(pop.facts)
          ? "Away from team"
          : pop.legal_severity === "major"
            ? "Under review"
            : null,
    },
  ];
  if (pop.waiver_result && Array.isArray(pop.waiver_result.facts)) {
    for (const f of pop.waiver_result.facts) {
      if (f && f.label) stats.push({ label: f.label, value: f.value, sub: f.sub || "" });
    }
  }
  if (Array.isArray(pop.facts)) stats.push(...pop.facts.filter((f) => f && f.label));
  if (demand) {
    stats.push({
      label: "Trade value",
      value: `${demand.value_before ?? "—"} → ${demand.value_after ?? "—"}`,
      sub: demand.value_delta != null ? `Δ ${demand.value_delta}` : "",
    });
    if (demand.remaining_seconds != null) {
      const sec = Math.max(0, Math.floor(Number(demand.remaining_seconds) || 0));
      stats.push({
        label: "Crisis timer",
        value: `${Math.floor(sec / 60)}:${String(sec % 60).padStart(2, "0")}`,
        sub: demand.formal_crisis ? "Real-time deadline" : "",
      });
    }
    if (demand.agent?.name) {
      stats.push({ label: "Agent", value: demand.agent.name, sub: demand.agent.style_label || "" });
    }
    stats.push({
      label: "Willing destinations",
      value: demand.destination_label || `${(demand.preferred_destinations || []).length || 0} teams`,
    });
  }
  if (hasGames && (!Array.isArray(pop.facts) || pop.return_date)) {
    stats.push({
      label: "Expected return",
      value: pop.return_estimate || `${pop.games_remaining} games`,
      sub: pop.return_date || "",
    });
  }

  // Only show the impact section when there is something real to say (never a filler line).
  const hasImpactContent = Boolean(
    impactText ||
      pop.overall_delta != null ||
      pop.overall_before != null ||
      pop.base_overall != null ||
      (hasGames && !Array.isArray(pop.facts)) ||
      (Array.isArray(pop.impact_lines) && pop.impact_lines.length)
  );

  let actions;
  if (Array.isArray(pop.actions)) {
    actions = pop.actions.filter((a) => a && a.id);
  } else if (pop.kind === "breaking_news" || pop.kind === "waiver") {
    actions = [];
  } else {
    actions = [
      { id: "storylines", label: "Read the story", primary: !demand },
      { id: demand ? "tradehub" : "roster", label: demand ? "Open the Trade Desk" : "Open roster", primary: Boolean(demand) },
    ];
  }

  return (
    <MediaAlertShell pop={{ ...pop, source_label: sourceLabel, headline: pop.headline || sourceLabel }} onDismiss={onDismiss} onAction={onAction} actions={actions} queueCount={queueCount}>
      <FactList facts={stats} />

      {demand?.dossier_label ? (
        <p className="media-alert__callout">{demand.dossier_label}</p>
      ) : null}

      {pop.cause ? (
        <section className="media-alert__section">
          <h4 className="media-alert__section-title">Why</h4>
          <p className="media-alert__story">{pop.cause}</p>
        </section>
      ) : null}

      {Array.isArray(pop.trigger_reasons) && pop.trigger_reasons.length ? (
        <section className="media-alert__section">
          <h4 className="media-alert__section-title">What set it off</h4>
          <ul className="media-alert__impact-list">
            {pop.trigger_reasons.map((row, idx) => (
              <li key={`${row.code || "trigger"}-${idx}`}>
                <strong>{String(row.label || row.code || "Signal")}</strong>
                {row.value != null ? `: ${String(row.value)}` : ""}
              </li>
            ))}
          </ul>
        </section>
      ) : pop.trigger_reason ? (
        <section className="media-alert__section">
          <h4 className="media-alert__section-title">What set it off</h4>
          <p className="media-alert__story">{String(pop.trigger_reason)}</p>
        </section>
      ) : null}

      {pop.kind === "waiver" && !pop.waiver_result && pop.player_card && (pop.player_card.age || pop.player_card.waiver) ? null : (
        <section className="media-alert__section">
          <h4 className="media-alert__section-title">{demand ? "What he wants" : "What happened"}</h4>
          <p className="media-alert__story">{storyText}</p>
        </section>
      )}

      {demand ? (
        <section className="media-alert__section media-alert__section--impact">
          <h4 className="media-alert__section-title">His trade value</h4>
          <OvrImpactBlock
            before={demand.value_before}
            after={demand.value_after}
            delta={demand.value_delta}
            reason={
              demand.disruptor
                ? "Disruptor penalty — value torpedoed while forcing a move"
                : "Demand discount — clubs leverage his desire to leave"
            }
          />
        </section>
      ) : hasImpactContent ? (
        <section className="media-alert__section media-alert__section--impact">
          <h4 className="media-alert__section-title">What it means for you</h4>
          <OvrImpactBlock
            before={pop.overall_before ?? pop.base_overall}
            after={pop.overall_after ?? pop.effective_overall}
            delta={pop.overall_delta}
            reason={
              pop.impact_reason ||
              pop.cause ||
              (hasGames
                ? "Player temporarily unavailable — investigation / conduct penalty"
                : "Temporary performance modifier from verified franchise trigger")
            }
          />
          {impactText && !pop.overall_delta ? <p className="media-alert__impact-line">{impactText}</p> : null}
          {Array.isArray(pop.impact_lines) && pop.impact_lines.length ? (
            <ul className="media-alert__impact-list">
              {pop.impact_lines.map((line, idx) => (
                <li key={idx}>{String(line)}</li>
              ))}
            </ul>
          ) : null}
        </section>
      ) : null}

      {pop.requires_decision ? (
        <p className="media-alert__callout">He is waiting on your answer.</p>
      ) : null}
    </MediaAlertShell>
  );
}

function FaDecisionBody({ pop, onDismiss, onAction, queueCount = 0 }) {
  const accepted = pop.decision === "accepted";
  const decisionLabel = accepted
    ? "Signed"
    : pop.decision === "signed_elsewhere"
      ? "Signed elsewhere"
      : "Declined";
  const actions = accepted
    ? [
        { id: "lines", label: "Edit Lines" },
        { id: "roster", label: "View Roster", primary: true },
      ]
    : [{ id: "freeagency", label: "Free Agents", primary: true }];
  return (
    <MediaAlertShell pop={pop} onDismiss={onDismiss} onAction={onAction} actions={actions} queueCount={queueCount}>
      <FactList
        facts={[
          { label: "Decision", value: decisionLabel },
          { label: "Contract", value: accepted ? pop.terms || null : null },
        ]}
      />
      <section className="media-alert__section">
        <h4 className="media-alert__section-title">What he said</h4>
        <p className="media-alert__story">{pop.body}</p>
      </section>
    </MediaAlertShell>
  );
}

const SEVERITY = { minor: "Minor", moderate: "Moderate", major: "Serious" };

function gamesText(n) {
  return n == null ? "Unknown" : `${n} ${Number(n) === 1 ? "game" : "games"}`;
}

/** What it is, how bad, how long, how it happened. */
function injuryFacts({ type, tier, games, cause }) {
  const t = String(tier || "").toLowerCase();
  const what = String(type || "").replace(/_/g, " ");
  const how = String(cause || "");
  return [
    { label: "Injury", value: what && what.toLowerCase() !== t && !/ injury$/i.test(what) ? what : null },
    { label: "How bad", value: SEVERITY[t] || null },
    { label: "Out", value: gamesText(games) },
    { label: "How it happened", value: how ? how.charAt(0).toUpperCase() + how.slice(1) : null },
  ];
}

function InjuryBody({ pop, onDismiss, onAction, queueCount = 0 }) {

  return (
    <MediaAlertShell
      pop={{
        ...pop,
        source_label: "Injury",
        headline: pop.games != null ? `${pop.player_name || "Player"} is out ${gamesText(pop.games)}` : pop.headline,
        theme: "warning",
      }}
      onDismiss={onDismiss}
      onAction={onAction}
      queueCount={queueCount}
      actions={[
        { id: "lines", label: "Edit lines" },
        { id: "roster", label: "Open roster" },
      ]}
    >
      <FactList facts={injuryFacts({ type: pop.injury_type, tier: pop.tier, games: pop.games, cause: pop.cause })} />
      {pop.cover ? <p className="media-alert__callout">{pop.cover}</p> : null}
    </MediaAlertShell>
  );
}

function ShowcaseGameBody({ pop }) {
  const h = pop.home || {};
  const a = pop.away || {};
  const ot = pop.overtime ? " · OT" : "";
  return (
    <div className="showcase-popup__game">
      <div className="showcase-popup__scoreline">
        <span className="showcase-popup__mono">{h.abbr || "?"}</span>
        <span className="showcase-popup__score">
          {pop.home_goals}–{pop.away_goals}
          {ot}
        </span>
        <span className="showcase-popup__mono">{a.abbr || "?"}</span>
      </div>
      <div className="showcase-popup__sub">
        {h.name || ""} vs {a.name || ""}
      </div>
      {pop.outdoor ? (
        <div className="showcase-popup__outdoor">
          <span className="showcase-popup__outdoor-venue">{pop.venue}{pop.attendance ? ` · ${Number(pop.attendance).toLocaleString()} fans` : ""}</span>
          {pop.user_result ? <b className={`showcase-popup__outdoor-res is-${pop.user_result === "W" ? "w" : "l"}`}>{pop.user_result === "W" ? "Outdoor win: the room rides it all season" : "Outdoor loss: the hangover lingers"}</b> : null}
          {pop.morale_note ? <p>{pop.morale_note}</p> : null}
        </div>
      ) : null}
    </div>
  );
}

function LeagueNoticeBody({ pop }) {
  const kindLabel = String(pop?.kind || pop?.type || "league notice")
    .replace(/_/g, " ")
    .trim();
  const message =
    pop?.message ||
    pop?.body ||
    pop?.detail ||
    pop?.summary ||
    pop?.text ||
    "This league update is ready. Continue to return to the hub.";
  const steps = Array.isArray(pop?.how_to) ? pop.how_to.filter(Boolean) : [];
  return (
    <div className="showcase-popup__notice">
      <p className="showcase-popup__notice-kicker">{kindLabel}</p>
      <p className="showcase-popup__notice-copy">{String(message)}</p>
      {steps.length ? (
        <div className="showcase-popup__howto">
          <p className="showcase-popup__howto-title">How to do it</p>
          <ol>
            {steps.map((t, i) => <li key={i}>{String(t)}</li>)}
          </ol>
        </div>
      ) : null}
    </div>
  );
}

function WjcBody({ pop }) {
  const [openRr, setOpenRr] = useState(false);
  const standings = pop.standings || [];
  const medals = pop.medal_labels || {};
  const complete = Boolean(pop.medals_final || pop.wjc_phase === "complete");
  const dayNum = pop.wjc_day;
  const dayTot = pop.wjc_days_total;
  const calIso = pop.calendar_iso;
  const rrGames = useMemo(() => (pop.round_robin_games || []).slice(), [pop]);

  return (
    <div className="showcase-popup__wjc">
      {dayNum && dayTot ? (
        <p className="showcase-popup__wjc-banner">
          U20 World Juniors — day {dayNum} of {dayTot}
          {calIso ? <span className="showcase-popup__wjc-iso"> · {calIso}</span> : null}
          {!complete ? <span className="showcase-popup__wjc-live"> · tournament in progress</span> : null}
        </p>
      ) : null}
      {complete ? (
        <div className="showcase-popup__medals">
          <div>
            <span className="showcase-popup__medal showcase-popup__medal--gold">Gold</span> {medals.gold || "—"}
          </div>
          <div>
            <span className="showcase-popup__medal showcase-popup__medal--silver">Silver</span> {medals.silver || "—"}
          </div>
          <div>
            <span className="showcase-popup__medal showcase-popup__medal--bronze">Bronze</span> {medals.bronze || "—"}
          </div>
        </div>
      ) : (
        <p className="showcase-popup__muted">Medals are awarded after the gold medal game (Jan 5).</p>
      )}
      {Array.isArray(pop.user_highlights) && pop.user_highlights.length ? (
        <div className="showcase-popup__wjc-yours">
          <h4 className="showcase-popup__h">{complete ? "Your prospects — tournament totals" : "Your prospects at the tournament"}</h4>
          <ul>
            {pop.user_highlights.map((h) => (
              <li key={h.player_id || h.name}>
                <b>{h.name}</b> <span>{h.country || ""}{h.position ? ` · ${h.position}` : ""}</span>
                {h.gp ? <em>{h.gp} GP · {h.g}G {h.a}A · {h.pts} PTS</em> : <em>Dressing for his country</em>}
              </li>
            ))}
          </ul>
          {!complete ? <p className="showcase-popup__muted">No more daily pop-ups — follow along on the World Juniors desk. You'll get one recap at the final.</p> : null}
        </div>
      ) : null}
      <h4 className="showcase-popup__h">Round robin — standings to date</h4>
      <div className="showcase-popup__table-wrap">
        <table className="showcase-popup__table">
          <thead>
            <tr>
              <th>#</th>
              <th>Country</th>
              <th>GP</th>
              <th>W</th>
              <th>L</th>
              <th>GF</th>
              <th>GA</th>
              <th>Pts</th>
            </tr>
          </thead>
          <tbody>
            {standings.map((row) => (
              <tr key={row.code}>
                <td>{row.place}</td>
                <td>
                  <strong>{row.code}</strong> {row.label}
                </td>
                <td>{row.gp}</td>
                <td>{row.w}</td>
                <td>{row.l}</td>
                <td>{row.gf}</td>
                <td>{row.ga}</td>
                <td>{row.pts}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <button type="button" className="showcase-popup__toggle" onClick={() => setOpenRr((v) => !v)}>
        {openRr ? "Hide" : "Show"} all round-robin scores ({rrGames.length})
      </button>
      {openRr ? (
        <ul className="showcase-popup__rr">
          {rrGames.map((g, i) => (
            <li key={`rr-${i}`}>
              {g.home_label || g.home} {g.home_goals}–{g.away_goals} {g.away_label || g.away}
            </li>
          ))}
        </ul>
      ) : null}
    </div>
  );
}

function AllStarBody({ pop }) {
  const ua = pop.user_allstars || [];
  return (
    <div className="showcase-popup__asg">
      <div className="showcase-popup__scoreline showcase-popup__scoreline--lg">
        <span>{pop.team_a_label}</span>
        <span className="showcase-popup__score">
          {pop.team_a_score}–{pop.team_b_score}
        </span>
        <span>{pop.team_b_label}</span>
      </div>
      {pop.mvp && <p className="showcase-popup__highlight">MVP · {pop.mvp}</p>}
      {pop.games?.length>1 && <details><summary>All-Star Challenge · Scores and skills</summary>
        {pop.games.map((g,i)=><p key={i}>{g.a} {g.x} – {g.y} {g.b}</p>)}
        {pop.skills.map(x=><p key={x.event}>{x.event} · {x.winner}</p>)}</details>}
      {ua.length ? (
        <p className="showcase-popup__highlight">Your players selected: {ua.join(", ")}</p>
      ) : (
        <p className="showcase-popup__muted">No players from your organization made this year&apos;s showcase.</p>
      )}
    </div>
  );
}

function ShowcasePopupStyles() {
  return (
    null
  );
}

const DECISION_KICKERS = {
  mourning_honor: ["In memoriam", "Club decision"],
  mourning_support: ["In memoriam", "The room"],
  cap_plot_blackmail: ["Off the books", "Strictly confidential"],
  espionage_dirt: ["The back room", "Eyes only"],
  espionage_dry: ["The back room", "Report"],
  espionage_caught: ["League office", "Scandal"],
  espionage_found: ["Forensic audit", "Strictly confidential"],
  espionage_hook: ["Unknown caller", "Blackmail"],
  espionage_offer: ["Private line", "An offer"],
  wjc_u20_loan: ["World Juniors", "Loan request"],
};

function decisionKicker(decision) {
  const kind = String(decision?.kind || decision?.type || "").toLowerCase();
  if (DECISION_KICKERS[kind]) return DECISION_KICKERS[kind];
  if (kind.includes("injur")) return ["Medical", "Your call"];
  if (kind.includes("trade")) return ["Front office", "Your call"];
  if (kind.includes("contract") || kind.includes("cap")) return ["Cap office", "Your call"];
  return ["Front office", "Your call"];
}

/** Decisions store their answers as ``options`` (most) or ``choices`` (injury replacements). */
function decisionOptions(d) {
  if (Array.isArray(d?.options) && d.options.length) return d.options;
  return Array.isArray(d?.choices) ? d.choices : [];
}

/** Answers already sent, so a late server reply can't put the same question back on screen. */
const answeredDecisions = new Set();

function PermissionDecisionCard({ decision, onResolve }) {
  const [sent, setSent] = useState("");
  const [problem, setProblem] = useState("");
  const lock = React.useRef(false);
  const answer = useCallback(
    async (choiceId) => {
      if (lock.current) return;
      lock.current = true;
      setSent(choiceId);
      setProblem("");
      const res = await onResolve?.(decision.id, choiceId);
      if (res && res.ok === false) {
        setProblem(res.message || "That didn't go through. Try again.");
        setSent("");
        lock.current = false;
      }
    },
    [decision.id, onResolve]
  );
  const injury = decision?.injury && decision.injury.type ? decision.injury : null;
  const options = decisionOptions(decision);
  const [area, tag] = decisionKicker(decision);
  const kind = String(decision?.kind || "").toLowerCase();
  const tone = kind.startsWith("mourning") ? "memorial" : kind.startsWith("cap_plot") || kind.startsWith("espionage") ? "noir" : "office";
  const who = decision?.player_name || "";
  React.useEffect(() => {
    const onKey = (e) => {
      const t = e.target;
      if (t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.isContentEditable)) return;
      // Another full-screen room (e.g. the cap-plot folder) is on top: don't answer behind it.
      if (document.querySelector(".plot, .spy")) return;
      const n = Number(e.key);
      if (Number.isInteger(n) && n >= 1 && n <= options.length) {
        e.preventDefault();
        answer(options[n - 1].id);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [options, answer]);
  return (
    <div className="showcase-popup pdc-wrap" role="dialog" aria-modal="true" aria-label={decision?.title || "Decision"}>
      <div className="showcase-popup__backdrop showcase-popup__backdrop--v2" aria-hidden="true" />
      <section className={`pdc is-${tone}`}>
        <header className="pdc__head">
          <div className="pdc__kicker">
            <span className="pdc__chip">{area}</span>
            <span className="pdc__tag">{tag}</span>
          </div>
          <h2 className="pdc__title">{decision?.title || "Decision required"}</h2>
          {who && !String(decision?.title || "").includes(who) ? <p className="pdc__who">{who}</p> : null}
        </header>
        {injury ? (
          <dl className="pdc__facts">
            {injuryFacts(injury).filter((f) => f.value).map((f) => (
              <div key={f.label} className={f.label === "How it happened" ? "is-wide" : ""}>
                <dt>{f.label}</dt>
                <dd>{f.value}</dd>
              </div>
            ))}
          </dl>
        ) : null}
        <p className="pdc__body">{decision?.message || decision?.description || decision?.summary || "Choose before the day can advance."}</p>
        <div className={`pdc__options${options.length > 3 ? " is-grid" : ""}`}>
          {options.map((opt, i) => (
            <button
              key={opt.id}
              type="button"
              className={`pdc__opt${opt.recommended ? " is-rec" : ""}${sent === opt.id ? " is-sent" : ""}`}
              disabled={Boolean(sent)}
              onClick={() => answer(opt.id)}
            >
              <em className="pdc__key" aria-hidden="true">{i + 1}</em>
              <span className="pdc__opt-copy">
                <strong>{opt.label || opt.id}</strong>
                {opt.effect_summary || opt.description ? <small>{opt.effect_summary || opt.description}</small> : null}
              </span>
              {sent === opt.id ? (
                <span className="pdc__rec">Working…</span>
              ) : opt.recommended ? (
                <span className="pdc__rec">Staff pick</span>
              ) : null}
            </button>
          ))}
        </div>
        {problem ? <p className="pdc__problem" role="alert">{problem}</p> : null}
        <footer className="pdc__foot">The sim waits until you choose.</footer>
      </section>
    </div>
  );
}

/** Shown the moment a claim goes in: where you stand and what it does to your roster. */
function ClaimReceipt({ receipt, onClose }) {
  const close = React.useRef(null);
  React.useEffect(() => {
    close.current?.focus();
    const onKey = (e) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);
  return (
    <div className="showcase-popup pdc-wrap" role="dialog" aria-modal="true" aria-label={receipt.headline}>
      <div className="showcase-popup__backdrop showcase-popup__backdrop--v2" aria-hidden="true" onClick={onClose} />
      <section className="pdc is-office">
        <header className="pdc__head">
          <div className="pdc__kicker">
            <span className="pdc__chip">Waivers</span>
          </div>
          <h2 className="pdc__title">{receipt.headline}</h2>
        </header>
        {receipt.facts?.length ? (
          <dl className="pdc__facts">
            {receipt.facts.map((f) => (
              <div key={f.label}>
                <dt>{f.label}</dt>
                <dd>
                  {f.value}
                  {f.sub ? <small>{f.sub}</small> : null}
                </dd>
              </div>
            ))}
          </dl>
        ) : null}
        {receipt.summary ? <p className="pdc__body">{receipt.summary}</p> : null}
        {receipt.warning ? <p className="pdc__problem">{receipt.warning}</p> : null}
        <div className="pdc__options">
          <button ref={close} type="button" className="pdc__opt is-rec" onClick={onClose}>
            <span className="pdc__opt-copy">
              <strong>{receipt.failed ? "OK" : "Continue"}</strong>
            </span>
          </button>
        </div>
      </section>
    </div>
  );
}

export function ShowcasePopupLayer() {
  // Hold league pop-ups (waivers, injuries…) while a live game is on screen; they show after the game.
  const [liveOn, setLiveOn] = React.useState(() => typeof document !== "undefined" && !!document.querySelector(".lg-root"));
  React.useEffect(() => {
    const on = (e) => setLiveOn(!!e?.detail);
    window.addEventListener("nhl-live-sim", on);
    return () => window.removeEventListener("nhl-live-sim", on);
  }, []);
  const { franchiseState, onDismissShowcasePopups, setScreen, screen, resumeInterruptedSim, cancelSimResume, setStatsCentralTab, onResolveDecision, refreshFranchise, mergeFranchiseState } = useGameUI();
  const userTeamId = franchiseState?.user_team_id || franchiseState?.team?.team_id || "";
  const onTradeDesk = screen === SCREENS.TRADE;
  // Once the season is over, alerts from it (a two-game injury in January, a waiver claim) are
  // history: they used to stack up on top of every offseason event.
  const seasonOver = ["offseason", "post_cup"].includes(String(franchiseState?.season_phase || franchiseState?.phase || "").toLowerCase());
  const isLastSeasons = (p) =>
    seasonOver && p.kind !== "player_death" && (p.kind === "injury" || p.kind === "waiver" || Boolean(p.calendar_iso));
  const rawQueue = (franchiseState?.pending_ui_popups || []).filter(
    (p) =>
      p &&
      !isLastSeasons(p) &&
      !isFranchiseCinematicPopup(p) &&
      isImportantPopup(p, userTeamId) &&
      // Incoming trade calls don't stack on top of the Trade Desk; they come back on the next screen.
      !(onTradeDesk && p.trade_offer && Array.isArray(p.trade_offer.user_gets))
  );
  const hasPendingDecisions =
    Array.isArray(franchiseState?.pending_decisions) && franchiseState.pending_decisions.length > 0;
  // A death notice always comes first: the club decisions that follow it (Honouring him,
  // taking care of the room) make no sense before you have been told what happened.
  const deathNotices = rawQueue.filter((p) => p && p.kind === "player_death");
  const restQueue = rawQueue.filter((p) => p && p.kind !== "player_death");
  const visiblePopups = hasPendingDecisions
    ? [
        ...deathNotices,
        ...restQueue.filter((p) => p && p.kind === "injury"),
        ...restQueue.filter((p) => p && (p.kind === "legal_trouble" || p.kind === "storyline")),
        ...restQueue.filter(
          (p) => p && p.kind !== "injury" && p.kind !== "legal_trouble" && p.kind !== "storyline"
        ),
      ]
    : [...deathNotices, ...restQueue];
  const first = visiblePopups[0];
  const [flash, setFlash] = useState("");
  const [receipt, setReceipt] = useState(null);
  const closeReceipt = useCallback(() => {
    const resume = receipt?.resume;
    setReceipt(null);
    if (resume) resumeInterruptedSim?.();
  }, [receipt, resumeInterruptedSim]);
  // The alert built right after a sim can carry an incomplete player card (the waiver wire is still being
  // written while that response is built). Ask for fresh state once per alert; the next build has it all.
  const refreshedRef = React.useRef(new Set());
  useEffect(() => {
    const card = first?.player_card;
    const pid = first?.player_id;
    const key = String(first?.id || pid || "");
    if (!pid || !key || refreshedRef.current.has(key)) return;
    if (card && !Array.isArray(card._errors) && (card.age || card.waiver)) return;
    refreshedRef.current.add(key);
    const t = window.setTimeout(() => {
      try {
        refreshFranchise?.();
      } catch (e) {
        /* ignore */
      }
    }, 150);
    return () => window.clearTimeout(t);
  }, [first, refreshFranchise]);

  useEffect(() => {
    if (!flash) return undefined;
    const t = window.setTimeout(() => setFlash(""), 4500);
    return () => window.clearTimeout(t);
  }, [flash]);

  const queueLen = visiblePopups.length;
  const dismissingRef = React.useRef(false);
  const dismiss = useCallback(() => {
    if (!first || dismissingRef.current) return;
    dismissingRef.current = true;
    const pid = String(first.id || first.popup_id || "").trim();
    try {
      if (pid) onDismissShowcasePopups([pid]);
      else onDismissShowcasePopups([`__drop_first__:${String(first.kind || "popup")}`]);
      // Continue on the last alert of an interrupted multi-day sim resumes the remaining days.
      if (queueLen <= 1) resumeInterruptedSim?.();
    } finally {
      // Unlock on next tick so a resurrected identical alert can still be closed.
      window.setTimeout(() => {
        dismissingRef.current = false;
      }, 320);
    }
  }, [first, onDismissShowcasePopups, queueLen, resumeInterruptedSim]);

  useEffect(() => {
    dismissingRef.current = false;
  }, [first?.id, first?.popup_id, first?.kind]);

  const popupBlockingUi = Boolean(first) && !liveOn;
  useEffect(() => {
    if (!popupBlockingUi) {
      document.body.classList.remove("showcase-popup-open");
      return undefined;
    }
    document.body.classList.add("showcase-popup-open");
    return () => document.body.classList.remove("showcase-popup-open");
  }, [popupBlockingUi]);

  useEffect(() => {
    if (!first || liveOn) return undefined;
    const onKey = (event) => {
      if (event.key === "Escape") dismiss();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [first, dismiss, liveOn]);

  const pendingDecisions = (Array.isArray(franchiseState?.pending_decisions) ? franchiseState.pending_decisions : [])
    .filter((d) => d && decisionOptions(d).length && !answeredDecisions.has(`${franchiseState?.session_id || ""}:${d.id}`));
  // A retirement talk stays on screen after he answers, until the GM closes it.
  const topDecision = pendingDecisions[0] || null;
  const topTalk = isRetirementDecision(topDecision) ? topDecision : null;
  const [heldTalk, setHeldTalk] = useState(null);
  const [hearing, setHearing] = useState("");
  const onRetirementScreen = typeof document !== "undefined" && !!document.querySelector(".ret2-root");
  useEffect(() => {
    // The Retirements screen runs its own talk. Holding a copy here as well left a stale talk
    // behind: once the GM answered on that screen and moved on, this layer re-opened the finished
    // talk and answering it failed with "Decision ... not found".
    if (onRetirementScreen) {
      if (heldTalk) setHeldTalk(null);
      return;
    }
    if (topTalk && (!heldTalk || heldTalk.id !== topTalk.id)) setHeldTalk(topTalk);
  }, [topTalk, heldTalk, onRetirementScreen]);
  // Every club is empty until the fantasy draft is done.
  if (franchiseState?.fantasy_draft_pending) return <FantasyDraftRoom />;
  if (franchiseState?.expansion_draft_pending) return <ExpansionDraftRoom />;
  // The GM was arrested: nothing else matters, the save is over.
  if (franchiseState?.cap_plot_game_over) {
    return <CapPlotGameOver info={franchiseState.cap_plot_game_over} onNewGame={() => setScreen?.(SCREENS.SETUP)} />;
  }
  // Naming the captain comes first at the start of a season; the news waits until that is done.
  if (liveOn || (franchiseState?.captain_choice?.open && screen !== SCREENS.SIM_TRACKER)) return null;
  if (hearing) return <ArbitrationRoom playerId={hearing} onClose={() => setHearing("")} onDone={() => { setHearing(""); refreshFranchise?.(); window.dispatchEvent(new Event("nhl-hearing-done")); }} />;
  if (receipt) return <ClaimReceipt receipt={receipt} onClose={closeReceipt} />;
  // After a team disaster, your club rebuilds through the emergency draft before anything else.
  if (franchiseState?.disaster_draft_pending && !first) {
    return <DisasterDraftRoom onDone={() => refreshFranchise?.()} />;
  }

  if (heldTalk && !onRetirementScreen) {
    return (
      <RetirementTalk
        key={heldTalk.id}
        decision={topTalk && topTalk.id === heldTalk.id ? topTalk : heldTalk}
        talks={franchiseState?.retirement_talks || {}}
        franchiseState={franchiseState}
        mergeFranchiseState={mergeFranchiseState}
        onClose={() => setHeldTalk(null)}
      />
    );
  }

  if (pendingDecisions.length && first?.kind !== "player_death") {
    if (topTalk) return null;
    return (
      <PermissionDecisionCard
        key={topDecision.id}
        decision={topDecision}
        onResolve={async (did, cid) => {
          const res = await onResolveDecision?.(did, cid);
          if (res && res.ok === false) return res;
          answeredDecisions.add(`${franchiseState?.session_id || ""}:${did}`);
          // Last thing on the desk answered (and no alerts left behind it): pick the paused sim back up.
          if (!visiblePopups.length && !(res?.left > 0)) resumeInterruptedSim?.();
          return res;
        }}
      />
    );
  }

  if (!first) {
    return flash ? (
      <>
        <ShowcasePopupStyles />
        <div className="alert-flash" role="status">{flash}</div>
      </>
    ) : null;
  }

  const kind = first.kind;
  const dismissAll = () => {
    const ids = visiblePopups.map((p) => String(p.id || p.popup_id || "").trim()).filter(Boolean);
    if (ids.length) {
      onDismissShowcasePopups(ids);
      resumeInterruptedSim?.();
    } else dismiss();
  };
  const theme = resolveAlertTheme(first);

  const tradeQueueIds = visiblePopups.filter(isTradePopup).map((p) => p.id).filter(Boolean);
  const dismissAllTrades = () => {
    if (tradeQueueIds.length) onDismissShowcasePopups(tradeQueueIds);
  };

  const handleAction = (act) => {
    if (!act || dismissingRef.current) return;
    // Going to another screen to act on the alert ends the paused sim; a waiver claim
    // is answered in place, so the sim may still resume.
    if (act.id === "waiver_claim") {
      // Register the claim BEFORE the paused sim resumes. Dismissing first resumed the
      // sim in parallel, the next day closed the window, and the claim landed on a
      // resolved entry ("no longer on waivers").
      const pid = act.player_id || first.player_id;
      const name = first.player_name || first.name || "player";
      const popId = String(first.id || first.popup_id || "").trim();
      const wasLast = queueLen <= 1;
      dismissingRef.current = true;
      if (popId) onDismissShowcasePopups([popId]);
      else onDismissShowcasePopups([`__drop_first__:${String(first.kind || "popup")}`]);
      claimWaiverPlayer(pid, true)
        .then((r) => {
          const ok = r?.ok && !r.already_yours;
          setReceipt({
            headline: ok ? `Claim in on ${name}` : `No claim on ${name}`,
            summary: ok ? "You get the answer when the waiver window closes." : r?.reason || "The claim didn't go through.",
            failed: !ok,
            ...(ok ? r.receipt : null),
            resume: wasLast,
          });
        })
        .catch((e) =>
          setReceipt({
            headline: `No claim on ${name}`,
            summary: e?.response?.data?.detail || e?.message || "The claim didn't go through.",
            failed: true,
            resume: wasLast,
          })
        )
        .finally(() => {
          dismissingRef.current = false;
        });
      return;
    }
    cancelSimResume?.();
    dismiss();
    if (act.id === "waivers") setScreen?.(SCREENS.ROSTER);
    else if (act.id === "storylines") setScreen?.(SCREENS.STORYLINES);
    else if (act.id === "roster") setScreen?.(SCREENS.ROSTER);
    else if (act.id === "calendar") setScreen?.(SCREENS.CALENDAR);
    else if (act.id === "negotiations") setScreen?.(SCREENS.NEGOTIATIONS);
    else if (act.id === "season_hub") setScreen?.(SCREENS.SEASON_HUB);
    else if (act.id === "tradehub") setScreen?.(SCREENS.TRADE);
    else if (act.id === "lines") setScreen?.(SCREENS.EDIT_LINES);
    else if (act.id === "freeagency") setScreen?.(SCREENS.FREE_AGENCY);
    else if (act.id === "open_film") {
      setLegacyFocus({ section: "films" });
      try {
        sessionStorage.setItem("film-open", "latest");
      } catch {
        /* storage off */
      }
      setScreen?.(SCREENS.LEGACY_HALL);
    }
    else if (act.id === "open_building") {
      try {
        sessionStorage.setItem("gmo-tab", "building");
      } catch {
        /* storage off */
      }
      setScreen?.(SCREENS.GM_OFFICE);
    }
    else if (act.id === "open_hearing") setHearing(String(act.player_id || first.player_id || ""));
    else if (act.id === "open_people" || act.id === "open_race" || act.id === "open_hindsight" || act.id === "open_medical" || act.id === "open_family" || act.id === "open_after" || act.id === "open_room" || act.id === "open_school" || act.id === "open_rival" || act.id === "open_tradition" || act.id === "open_rumour" || act.id === "open_plays" || act.id === "open_panel" || act.id === "open_tapes" || act.id === "open_allstar" || act.id === "open_naming" || act.id === "open_ebug" || act.id === "open_book" || act.id === "open_rookies" || act.id === "open_sale" || act.id === "open_rules" || act.id === "open_abroad" || act.id === "open_long" || act.id === "open_exit" || act.id === "open_blood" || act.id === "open_last" || act.id === "open_poll") {
      try {
        sessionStorage.setItem("gmo-tab", { open_race: "race", open_hindsight: "hindsight", open_medical: "medical", open_family: "families", open_after: "after", open_room: "room", open_school: "school", open_rival: "rival", open_tradition: "tradition", open_rumour: "rumour", open_plays: "plays", open_panel: "panel", open_tapes: "tapes", open_allstar: "allstar", open_naming: "naming", open_ebug: "ebug", open_book: "book", open_rookies: "rookies", open_sale: "sale", open_rules: "house", open_abroad: "abroad", open_long: "long", open_exit: "exit", open_blood: "blood", open_last: "last", open_poll: "poll" }[act.id] || "people");
      } catch {
        /* storage off */
      }
      setScreen?.(SCREENS.GM_OFFICE);
    }
    else if (act.id === "open_agents") {
      try {
        sessionStorage.setItem("gmo-tab", "agents");
      } catch {
        /* storage off */
      }
      setScreen?.(SCREENS.GM_OFFICE);
    }
    else if (act.id === "open_country") {
      try {
        sessionStorage.setItem("gmo-tab", "country");
      } catch {
        /* storage off */
      }
      setScreen?.(SCREENS.GM_OFFICE);
    }
    else if (act.id === "open_job") {
      try {
        sessionStorage.setItem("gmo-tab", "job");
      } catch {
        /* storage off */
      }
      setScreen?.(SCREENS.GM_OFFICE);
    }
    else if (act.id === "open_coaches") {
      try {
        sessionStorage.setItem("gmo-tab", "coaches");
      } catch {
        /* storage off */
      }
      setScreen?.(SCREENS.GM_OFFICE);
    }
    else if (act.id === "open_europe") setScreen?.(SCREENS.EUROPE);
    else if (act.id === "open_design_studio") {
      try {
        sessionStorage.setItem("ds-focus", JSON.stringify({ slot: act.slot || first?.design_slot || "home", mode: "jersey" }));
      } catch {
        /* storage off */
      }
      setScreen?.(SCREENS.FRANCHISE_IDENTITY);
    }
    else if (act.id === "standings") {
      setStatsCentralTab?.("standings");
      setScreen?.(SCREENS.STATS);
    }
  };

  const isObituary = kind === "player_death";
  const isMediaAlert =
    isObituary ||
    kind === "storyline" ||
    kind === "legal_trouble" ||
    kind === "injury" ||
    kind === "player_meeting" ||
    kind === "breaking_news" ||
    kind === "waiver" ||
    kind === "fa_decision";
  const isTradeAlert = isMediaAlert && isTradePopup(first);

  return (
    <>
      <ShowcasePopupStyles />
      <div className={`showcase-popup showcase-popup--v2 ${isObituary ? "showcase-popup--obituary" : ""}`}>
      <div
        className="showcase-popup__backdrop showcase-popup__backdrop--v2"
        aria-hidden
        onClick={isObituary ? undefined : dismiss}
      />
      <div
        className={`showcase-popup__panel showcase-popup__panel--v2 ${isMediaAlert ? "showcase-popup__panel--media dd-box" : ""} ${isTradeAlert ? "showcase-popup__panel--trade-wire" : ""} ${isObituary ? "showcase-popup__panel--obituary" : ""} ${first?.player_card && (first.player_card.age || first.player_card.waiver || first.player_card.season) ? "showcase-popup__panel--card" : ""} showcase-popup__panel--${theme}`}
        role="dialog"
        aria-modal="true"
        aria-labelledby="showcase-popup-title"
        onMouseDown={(event) => event.stopPropagation()}
        onClick={(event) => event.stopPropagation()}
        onPointerDown={(event) => event.stopPropagation()}
      >
        {visiblePopups.length > 1 || flash ? (
          <div className="alert-queue-bar">
            {visiblePopups.length > 1 ? (
              <span className="alert-queue-bar__count">
                <strong>{visiblePopups.length - 1}</strong> more after this
              </span>
            ) : null}
            {flash ? <span className="alert-queue-bar__flash">{flash}</span> : null}
            <span className="alert-queue-bar__spacer" />
            {tradeQueueIds.length > 1 ? (
              <button type="button" className="alert-queue-bar__btn dd-btn dd-btn--secondary" onClick={dismissAllTrades}>
                Clear trades ({tradeQueueIds.length})
              </button>
            ) : null}
            {visiblePopups.length > 1 ? (
              <button type="button" className="alert-queue-bar__btn dd-btn dd-btn--secondary" onClick={dismissAll}>
                Dismiss all
              </button>
            ) : null}
          </div>
        ) : null}
        {!isMediaAlert ? (
          <header className="showcase-popup__head">
            <h2 id="showcase-popup-title" className="showcase-popup__title">
              {first.title || "League showcase"}
            </h2>
            {first.season_label ? <div className="showcase-popup__season">{first.season_label}</div> : null}
          </header>
        ) : null}
        <div className="showcase-popup__body">
          {kind === "wjc_tournament" ? <WjcBody pop={first} /> : null}
          {kind === "showcase_game" ? <ShowcaseGameBody pop={first} /> : null}
          {kind === "allstar_game" ? <AllStarBody pop={first} /> : null}
          {kind === "player_death" ? <ObituaryBody pop={first} onDismiss={dismiss} /> : null}
          {kind === "injury" ? (
            <InjuryBody pop={first} onDismiss={dismiss} onAction={handleAction} queueCount={visiblePopups.length} />
          ) : null}
          {kind === "storyline" || kind === "legal_trouble" || kind === "player_meeting" || kind === "breaking_news" || kind === "waiver" ? (
            <StorylineBody
              pop={first}
              onDismiss={dismiss}
              onDismissAllTrades={dismissAllTrades}
              onAction={handleAction}
              queuedTradeCount={tradeQueueIds.length}
              queueCount={visiblePopups.length}
            />
          ) : null}
          {kind === "fa_decision" ? (
            <FaDecisionBody pop={first} onDismiss={dismiss} onAction={handleAction} queueCount={visiblePopups.length} />
          ) : null}
          {!["wjc_tournament", "showcase_game", "allstar_game", "injury", "storyline", "legal_trouble", "player_meeting", "breaking_news", "waiver", "fa_decision", "player_death"].includes(
            kind
          ) ? (
            <LeagueNoticeBody pop={first} />
          ) : null}
        </div>
        {!isMediaAlert ? (
          <footer className="showcase-popup__foot">
            {/* League notices with a job to do (outdoor-game jersey, jersey release) carry action
                buttons; they used to render only "Continue", so the way to the Design Studio was hidden. */}
            {Array.isArray(first.actions) && first.actions.some((a) => a && a.id) ? (
              <div className="showcase-popup__actions">
                {first.actions.filter((a) => a && a.id).map((act) => (
                  <button
                    key={act.id}
                    type="button"
                    className={`showcase-popup__btn showcase-popup__btn--action${act.primary ? " is-primary" : ""}`}
                    onClick={() => handleAction(act)}
                  >
                    {act.label || act.id}
                  </button>
                ))}
              </div>
            ) : (
              <span />
            )}
            <button type="button" className="showcase-popup__btn" onClick={dismiss}>
              Continue
            </button>
          </footer>
        ) : null}
      </div>
    </div>
    </>
  );
}
