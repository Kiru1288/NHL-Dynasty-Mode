import React, { useLayoutEffect, useMemo, useRef, useState } from "react";
import { pickFranchiseData } from "../shared/eventHelpers";
import PlayerHeadshot from "../../components/PlayerHeadshot";
import TeamLogoBadge from "../../components/ui/TeamLogoBadge";
import { resolveFranchiseTeamLogo } from "../../utils/teamLogos";
import {
  formatCapChange,
  formatCapMoney,
  formatCapPercent,
  normalizeMoneyToMillions,
  pickCapReport,
  seasonCapLabel,

} from "./capReportHelpers";

/* ------------------------------------------------------------------ helpers */

const POS_GROUPS = [
  { key: "F", label: "Forwards" },
  { key: "D", label: "Defence" },
  { key: "G", label: "Goalies" },
];

function asArrayLen(value) {
  return Array.isArray(value) ? value.length : 0;
}

function num(value) {
  if (value === undefined || value === null || value === "") return null;
  const n = Number(value);
  return Number.isFinite(n) ? n : null;
}

function m(value) {
  return normalizeMoneyToMillions(value);
}

function money(value) {
  return formatCapMoney(value);
}

function CapSeasonGrowth({ change, percent, compact = false }) {
  const delta = m(change);
  if (delta == null || Math.abs(delta) < 0.05) return null;
  const up = delta > 0;
  const amount = formatCapChange(delta);
  return (
    <span
      className={`cx-cap-grow${up ? " is-up" : " is-down"}${compact ? " is-compact" : ""}`}
      title={`The salary cap ${up ? "rose" : "fell"} ${amount} (${formatCapPercent(percent)}) from last season.`}
    >
      <svg viewBox="0 0 12 12" aria-hidden="true">
        {up ? <path d="M6 1.2 10.6 7H8.2V10.8H3.8V7H1.4Z" /> : <path d="M6 10.8 1.4 5H3.8V1.2H8.2V5H10.6Z" />}
      </svg>
      <b>{compact ? amount : `${amount} cap`}</b>
    </span>
  );
}

/** Contract-level precision: $0.85M, $10.13M. */
function money2(value) {
  const v = m(value);
  if (v == null) return "—";
  const sign = v < 0 ? "-" : "";
  return `${sign}$${Math.abs(v).toFixed(2)}M`;
}

function pct(value, digits = 1) {
  const v = num(value);
  return v == null ? "—" : `${v.toFixed(digits)}%`;
}

function ordinal(n) {
  const v = Number(n);
  if (!Number.isFinite(v)) return "—";
  const s = ["th", "st", "nd", "rd"];
  const mod = v % 100;
  return `${v}${s[(mod - 20) % 10] || s[mod] || s[0]}`;
}

function seasonLabel(franchiseState) {
  const year = franchiseState?.season_year || franchiseState?.seasonYear;
  return year ? `${year}–${Number(year) + 1}` : "";
}

function shortSeason(label) {
  const raw = String(label || "");
  const parts = raw.split(/[-–]/);
  if (parts.length < 2) return raw;
  return `${parts[0]}–${String(parts[1]).slice(-2)}`;
}

function posGroup(row) {
  if (row?.pos_group) return row.pos_group;
  const p = String(row?.position || "").toUpperCase();
  if (p.startsWith("G")) return "G";
  if (p.startsWith("D") || p === "LD" || p === "RD") return "D";
  return "F";
}

function expiryText(row) {
  const rights = String(row?.rights || "").toUpperCase();
  if (row?.pending_july1 || Number(row?.years_remaining) <= 0) {
    return { when: "This summer", rights };
  }
  const yr = num(row?.expiry_year);
  return { when: yr ? `Summer ${yr}` : `${row?.years_remaining} yrs`, rights };
}

function contractNote(row) {
  const notes = [];
  if (row?.extension_signed && row?.extension_aav) {
    notes.push(`Extended ${money2(row.extension_aav)} × ${row.extension_years || "?"}`);
  }
  if (row?.entry_level) notes.push("Entry-level");
  if (row?.two_way) notes.push("Two-way");
  if (row?.value_label === "Bargain") notes.push("Bargain");
  if (row?.value_label === "Bad") notes.push("Overpaid");
  return notes.join(" · ");
}

function headshotPlayer(row) {
  return { ...row, id: row?.player_id || row?.id, name: row?.name, position: row?.position };
}

function logoFor(name, abbrev) {
  return resolveFranchiseTeamLogo({ name, team_name: name, abbrev }, name);
}

/* --------------------------------------------------------------- components */

function SectionHead({ title, note }) {
  return (
    <div className="capr2-sechead">
      <div className="capr2-sechead-name" role="heading" aria-level={2}>{title}</div>
      {note ? <p className="capr2-sechead-note">{note}</p> : null}
    </div>
  );
}

function CapMeter({ cap, floor, payroll, byPosition }) {
  const capV = m(cap) || 0;
  const payV = m(payroll) || 0;
  const scale = Math.max(capV, payV, 1);
  const segs = POS_GROUPS.map((g) => {
    const row = (byPosition || []).find((r) => r.group === g.key) || {};
    return { key: g.key, label: g.label, value: m(row.total) || 0, count: row.count || 0 };
  }).filter((s) => s.value > 0);
  const posSum = segs.reduce((a, s) => a + s.value, 0);
  const other = Math.max(0, payV - posSum);
  if (!segs.length && payV > 0) {
    segs.push({ key: "P", label: "Payroll", value: payV, count: 0 });
  } else if (other > 0.01) {
    segs.push({ key: "O", label: "Other charges", value: other, count: 0 });
  }
  const floorV = m(floor);
  const floorLeft = floorV != null ? Math.min(100, (floorV / scale) * 100) : null;
  const usedPct = capV > 0 ? (payV / capV) * 100 : 0;
  return (
    <div className="capr2-meter">
      <div className="capr2-meter-top">
        <span>
          <b>{money(payV)}</b> committed · {pct(usedPct, 0)} of the cap
        </span>
        <span>
          Ceiling <b>{money(capV)}</b>
        </span>
      </div>
      <div className="capr2-meter-track" role="img" aria-label={`${Math.round(usedPct)}% of the salary cap used`}>
        {segs.map((s) => (
          <span
            key={s.key}
            className={`capr2-meter-seg is-${s.key}`}
            style={{ width: `${(s.value / scale) * 100}%` }}
            title={`${s.label}: ${money2(s.value)}${s.count ? ` (${s.count} players)` : ""}`}
          />
        ))}
        {floorLeft != null ? (
          <i className="capr2-meter-floor" style={{ left: `${floorLeft}%` }} title={`Cap floor ${money(floorV)}`} />
        ) : null}
      </div>
      <div className="capr2-meter-legend">
        {segs.map((s) => (
          <span key={s.key} className="capr2-legend-item">
            <i className={`capr2-swatch is-${s.key}`} />
            {s.label} <b>{money(s.value)}</b>
          </span>
        ))}
        {floorV != null ? (
          <span className="capr2-legend-item">
            <i className="capr2-swatch is-floor" />
            Floor <b>{money(floorV)}</b>
          </span>
        ) : null}
        <span className="capr2-legend-item">
          <i className="capr2-swatch is-space" />
          Open <b>{money(Math.max(0, capV - payV))}</b>
        </span>
      </div>
    </div>
  );
}

const SORTS = {
  cap: (a, b) => (num(b.cap_hit) || 0) - (num(a.cap_hit) || 0),
  ovr: (a, b) => (num(b.ovr) || 0) - (num(a.ovr) || 0),
  age: (a, b) => (num(a.age) || 0) - (num(b.age) || 0),
  yrs: (a, b) => (num(b.years_remaining) || 0) - (num(a.years_remaining) || 0),
};

/** How many fixed-height rows fit in a box (minus a header), re-measured on resize. The report never scrolls. */
function useFitCount(rowPx, headPx = 0) {
  const ref = useRef(null);
  const [n, setN] = useState(10);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el || typeof ResizeObserver === "undefined") return undefined;
    const measure = () => setN(Math.max(2, Math.floor((el.clientHeight - headPx) / rowPx)));
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, [rowPx, headPx]);
  return [ref, n];
}

function Pager({ page, pages, onPage, label }) {
  if (pages <= 1) return label ? <span className="capr2-pager-note">{label}</span> : null;
  return (
    <div className="capr2-pager" role="group" aria-label="Pages">
      {label ? <span className="capr2-pager-note">{label}</span> : null}
      <button type="button" className="capr2-pager-step" disabled={page <= 0} onClick={() => onPage(page - 1)} aria-label="Previous page">
        ‹
      </button>
      <span>
        Page <b>{page + 1}</b> of {pages}
      </span>
      <button type="button" className="capr2-pager-step" disabled={page >= pages - 1} onClick={() => onPage(page + 1)} aria-label="Next page">
        ›
      </button>
    </div>
  );
}

function ContractTable({ contracts, cap }) {
  const [level, setLevel] = useState("NHL");
  const [sortKey, setSortKey] = useState("cap");
  const counts = useMemo(() => {
    const nhl = contracts.filter((r) => r.level === "NHL").length;
    return { NHL: nhl, MINORS: contracts.length - nhl, ALL: contracts.length };
  }, [contracts]);
  const rows = contracts.filter((r) =>
    level === "ALL" ? true : level === "NHL" ? r.level === "NHL" : r.level !== "NHL"
  );
  const capV = m(cap) || 0;
  const maxHit = Math.max(0.01, ...contracts.map((r) => num(r.cap_hit) || 0));
  const items = [];
  POS_GROUPS.forEach((g) => {
    const list = rows.filter((r) => posGroup(r) === g.key).sort(SORTS[sortKey]);
    if (!list.length) return;
    const total = list.reduce((a, r) => a + (num(r.cap_hit) || 0), 0);
    items.push({ kind: "g", g, list, total });
    list.forEach((r) => items.push({ kind: "r", g, r }));
  });
  const [wrapRef, perPage] = useFitCount(50, 44);
  const [pageRaw, setPage] = useState(0);
  // Pages are built greedily; a page that starts mid-group repeats that group's header.
  const pages = [];
  let cur = [];
  let curGroup = null;
  items.forEach((it) => {
    if (it.kind === "g") curGroup = it;
    if (cur.length >= perPage || (it.kind === "g" && cur.length >= perPage - 1)) {
      pages.push(cur);
      cur = it.kind === "r" && curGroup ? [{ ...curGroup, cont: true }] : [];
    }
    cur.push(it);
  });
  if (cur.length) pages.push(cur);
  const pageCount = Math.max(1, pages.length);
  const page = Math.min(pageRaw, pageCount - 1);
  const pageItems = pages[page] || [];

  const sortHead = (key, label, cls = "") => (
    <th className={cls} aria-sort={sortKey === key ? "descending" : "none"}>
      <span
        role="button"
        tabIndex={0}
        className={`capr2-sort${sortKey === key ? " is-on" : ""}`}
        onClick={() => {
          setSortKey(key);
          setPage(0);
        }}
        onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && setSortKey(key)}
      >
        {label}
      </span>
    </th>
  );

  return (
    <section className="capr2-block capr2-contracts">
      <div className="capr2-contracts-head">
        <SectionHead
          title="Contracts"
          note={`Every deal in the organisation, grouped by position. ${counts.NHL} NHL · ${counts.MINORS} AHL/ECHL.`}
        />
        <div className="capr2-switch" role="tablist" aria-label="Roster level">
          {[
            ["NHL", `NHL (${counts.NHL})`],
            ["MINORS", `AHL & ECHL (${counts.MINORS})`],
            ["ALL", `All (${counts.ALL})`],
          ].map(([key, label]) => (
            <span
              key={key}
              role="tab"
              tabIndex={0}
              aria-selected={level === key}
              className={`capr2-switch-opt${level === key ? " is-on" : ""}`}
              onClick={() => {
                setLevel(key);
                setPage(0);
              }}
              onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && (setLevel(key), setPage(0))}
            >
              {label}
            </span>
          ))}
        </div>
      </div>
      <Pager page={page} pages={pageCount} onPage={setPage} label={`${rows.length} contracts`} />
      <div className="capr2-table-wrap" ref={wrapRef}>
        <table className="capr2-table">
          <thead>
            <tr>
              <th className="is-player">Player</th>
              {sortHead("age", "Age", "is-num")}
              {sortHead("ovr", "OVR", "is-num")}
              {sortHead("cap", "Cap hit", "is-num")}
              <th className="is-share">Share of cap</th>
              {sortHead("yrs", "Years left", "is-num")}
              <th>Expires</th>
              <th>Clause</th>
              <th>Notes</th>
            </tr>
          </thead>
          <tbody>
            {pageItems.map((it) => {
              if (it.kind === "g") {
                return (
                  <tr key={`g-${it.g.key}-${it.cont ? "c" : ""}`} className="capr2-group-row">
                    <td colSpan={9}>
                      <i className={`capr2-swatch is-${it.g.key}`} />
                      <b>
                        {it.g.label}
                        {it.cont ? " (continued)" : ""}
                      </b>
                      <span>
                        {it.list.length} contracts · {money(it.total)}
                        {capV > 0 ? ` · ${pct((it.total / capV) * 100)} of the cap` : ""}
                      </span>
                    </td>
                  </tr>
                );
              }
              const { r, g } = it;
              const exp = expiryText(r);
              const hit = num(r.cap_hit) || 0;
              return (
                <tr key={r.player_id || r.name} className={r.pending_july1 ? "is-expiring" : ""}>
                  <td className="is-player">
                    <div className="capr2-who">
                      <span className="capr2-face capr2-face--sm">
                        <PlayerHeadshot player={headshotPlayer(r)} size="sm" preferPhoto showFlag={false} />
                      </span>
                      <span className="capr2-who-text">
                        <b>{r.name}</b>
                        <span>
                          {r.position}
                          {r.level !== "NHL" ? ` · ${r.level}` : ""}
                        </span>
                      </span>
                    </div>
                  </td>
                  <td className="is-num">{r.age || "—"}</td>
                  <td className="is-num">{num(r.ovr) != null ? Math.round(r.ovr) : "—"}</td>
                  <td className="is-num is-money">{hit > 0 ? money2(hit) : <span className="capr2-dim">Exempt</span>}</td>
                  <td className="is-share">
                    <span className="capr2-share">
                      <span className="capr2-share-bar">
                        <i className={`is-${g.key}`} style={{ width: `${(hit / maxHit) * 100}%` }} />
                      </span>
                      <span>{r.cap_pct != null ? pct(r.cap_pct) : "—"}</span>
                    </span>
                  </td>
                  <td className="is-num">{r.pending_july1 ? 0 : r.years_remaining}</td>
                  <td>
                    {exp.when}
                    {exp.rights ? <span className={`capr2-rights is-${exp.rights.toLowerCase()}`}> {exp.rights}</span> : null}
                  </td>
                  <td>{r.clause || <span className="capr2-dim">—</span>}</td>
                  <td className="capr2-note">{contractNote(r) || <span className="capr2-dim">—</span>}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
        {!rows.length ? <p className="capr2-empty">No contracts at this level.</p> : null}
      </div>
    </section>
  );
}

function Obligations({ obligations, deadCap, retained, bonus }) {
  const o = obligations || {};
  const rows = [
    ["Buried in the minors", o.buried],
    ["Buyouts", o.buyouts],
    ["Retained salary", o.retained ?? retained],
    ["Bonus overage carried in", o.bonus_overage ?? bonus],
    ["Performance-bonus reserve", o.bonus_reserve],
    ["Other dead cap", o.other_dead],
    ["LTIR cap hit", o.ltir_cap_hit],
  ];
  const nonZero = rows.filter(([, v]) => (m(v) || 0) > 0.0005);
  const items = Array.isArray(o.items) ? o.items : [];
  return (
    <section className="capr2-block">
      <SectionHead
        title="Dead cap & other charges"
        note={
          o.retained_slots_max != null
            ? `Retention slots used: ${o.retained_slots_used || 0} of ${o.retained_slots_max}.${(m(o.ltir_pool) || 0) > 0 ? ` LTIR pool ${money2(o.ltir_pool)}.` : ""}`
            : ""
        }
      />
      {nonZero.length ? (
        <dl className="capr2-deflist">
          {nonZero.map(([label, v]) => (
            <div key={label}>
              <dt>{label}</dt>
              <dd>{money2(v)}</dd>
            </div>
          ))}
        </dl>
      ) : (
        <p className="capr2-plain">
          Clean books: no buried contracts, buyouts, retained salary or bonus carryover
          {(m(deadCap) || 0) > 0 ? ` (dead cap ${money2(deadCap)})` : ""}. Every dollar of payroll is on an active player.
        </p>
      )}
      {items.length ? (
        <ul className="capr2-items">
          {items.map((it, i) => (
            <li key={`${it.kind}-${it.name}-${i}`}>
              <span>
                <b>{it.name}</b> · {it.kind}
                {it.detail ? ` · ${it.detail}` : ""}
                {it.seasons_remaining != null ? ` · ${it.seasons_remaining} seasons left` : ""}
              </span>
              <span className="capr2-items-amt">{money2(it.amount)}</span>
            </li>
          ))}
        </ul>
      ) : null}
    </section>
  );
}

function Decisions({ expiringNow, expiringNext, capSpace }) {
  const top = (expiringNow || []).slice(0, 6);
  const bill = top.reduce((a, r) => a + (m(r.est_aav) || 0), 0);
  const left = (m(capSpace) || 0) - bill;
  return (
    <section className="capr2-block capr2-decisions">
      <SectionHead
        title="Key decisions"
        note={
          top.length
            ? `Top re-sign candidates by rating. Keeping all ${top.length} at the estimated market ask costs about ${money(bill)} and leaves ${money(left)} of space.`
            : "No pending free agents from your organisation this summer."
        }
      />
      {top.length ? (
        <div className="capr2-resign">
          {top.map((r) => (
            <div key={r.player_id || r.name} className="capr2-resign-item">
              <span className="capr2-face capr2-face--lg">
                <PlayerHeadshot player={headshotPlayer(r)} size="lg" preferPhoto showFlag={false} />
              </span>
              <div className="capr2-resign-body">
                <b className="capr2-resign-name">{r.name}</b>
                <span className="capr2-resign-meta">
                  {r.position} · {r.age || "?"} yrs · {num(r.ovr) != null ? `${Math.round(r.ovr)} OVR` : ""}
                  {num(r.potential) ? ` · ${Math.round(r.potential)} POT` : ""}
                </span>
                <span className="capr2-resign-meta">
                  <span className={`capr2-rights is-${String(r.rights || "").toLowerCase()}`}>{r.rights || "FA"}</span>
                  {(m(r.cap_hit) || 0) > 0 ? ` · was ${money2(r.cap_hit)}` : ""}
                </span>
                <span className="capr2-resign-ask">
                  {m(r.est_aav) != null ? (
                    <>
                      Est. ask <b>{money2(r.est_aav)}</b>
                      {r.est_term ? ` × ${r.est_term} yrs` : ""}
                    </>
                  ) : (
                    "No estimate yet"
                  )}
                </span>
              </div>
            </div>
          ))}
        </div>
      ) : null}
      {(expiringNow || []).length > top.length ? (
        <p className="capr2-plain capr2-more">
          Also expiring:{" "}
          {(expiringNow || [])
            .slice(top.length, top.length + 12)
            .map((r) => `${r.name} (${r.position}, ${r.rights || "FA"})`)
            .join(", ")}
          {(expiringNow || []).length > top.length + 12 ? ` and ${(expiringNow || []).length - top.length - 12} more` : ""}.
        </p>
      ) : null}
      {expiringNext?.length ? (
        <>
          <div className="capr2-subhead" role="heading" aria-level={3}>Expiring after next season</div>
          <ul className="capr2-nextlist">
            {expiringNext.map((r) => (
              <li key={r.player_id || r.name}>
                <span className="capr2-face capr2-face--xs">
                  <PlayerHeadshot player={headshotPlayer(r)} size="sm" preferPhoto showFlag={false} />
                </span>
                <span className="capr2-nextlist-name">
                  <b>{r.name}</b> {r.position} · {r.age}
                </span>
                <span className={`capr2-rights is-${String(r.rights || "").toLowerCase()}`}>{r.rights}</span>
                <span className="capr2-nextlist-amt">{money2(r.cap_hit)}</span>
              </li>
            ))}
          </ul>
        </>
      ) : null}
    </section>
  );
}

function LeagueTable({ rows, cap, rank, teamCount, capChange, capChangePercent }) {
  if (!rows?.length) return null;
  const capV = m(cap) || 0;
  const maxSpace = Math.max(...rows.map((r) => Math.abs(m(r.cap_space) || 0)), 1);
  return (
    <section className="capr2-block capr2-league">
      <SectionHead
        title="League cap space"
        note={rank ? `You rank ${ordinal(rank)} of ${teamCount || rows.length} in open cap space.` : "All clubs, most space first."}
      />
      <table className="capr2-ltable">
        <thead>
          <tr>
            <th className="is-num">#</th>
            <th>Team</th>
            <th className="is-num">Payroll</th>
            <th className="is-num">Space</th>
            <th className="is-bar">Room under {money(capV)}</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => {
            const space = m(r.cap_space) || 0;
            return (
              <tr key={r.team_id} className={r.is_user ? "is-user" : ""}>
                <td className="is-num">{r.rank}</td>
                <td>
                  <span className="capr2-lteam">
                    <TeamLogoBadge teamLogo={logoFor(r.team_name, r.abbrev)} teamName={r.team_name} size={30} variant="badge" />
                    <span>{r.team_name}</span>
                  </span>
                </td>
                <td className="is-num">{money(r.payroll)}</td>
                <td className={`is-num is-money${space < 0 ? " is-neg" : ""}`}>
                  {money(space)}
                  <CapSeasonGrowth change={capChange} percent={capChangePercent} compact />
                </td>
                <td className="is-bar">
                  <span className="capr2-hbar capr2-hbar--thin">
                    <i className={space < 0 ? "is-neg" : r.is_user ? "is-user" : "is-team"} style={{ width: `${(Math.abs(space) / maxSpace) * 100}%` }} />
                  </span>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </section>
  );
}

/* --------------------------------------------------------------------- main */


/* ------------------------------------------------------------- ledger v3 */

/** Every NHL contract across the next five seasons: who expires together, ELCs, extensions. */
function ContractHorizon({ contracts, commitments, cap }) {
  const seasons = (commitments || []).slice(0, 5);
  const nhl = (contracts || []).filter((r) => (r.level || "NHL") === "NHL");
  if (!nhl.length || !seasons.length) return null;
  const capV = m(cap) || 0;
  const groups = POS_GROUPS.map((g) => ({
    ...g,
    rows: nhl.filter((r) => posGroup(r) === g.key).sort((a, b) => (num(b.cap_hit) || 0) - (num(a.cap_hit) || 0)),
  })).filter((g) => g.rows.length);
  const cellFor = (r, k) => {
    const pending = r.pending_july1 || (num(r.years_remaining) || 0) <= 0;
    const yrs = pending ? 0 : num(r.years_remaining) || 0;
    if (k < yrs) return { kind: r.entry_level ? "elc" : "on", v: num(r.cap_hit) };
    if (r.extension_signed && num(r.extension_aav) && k < yrs + (num(r.extension_years) || 0)) return { kind: "ext", v: num(r.extension_aav) };
    if (k === yrs) return { kind: "free", rights: String(r.rights || "").toUpperCase() || "UFA", est: pending ? num(r.est_aav) : null };
    return { kind: "none" };
  };
  return (
    <section className="cx-horizon">
      <div className="cx-h">
        <span>Contract horizon</span>
        <em>
          <i className="cx-key is-on" /> Signed <i className="cx-key is-elc" /> Entry-level <i className="cx-key is-ext" /> Extension
          <i className="cx-key is-free" /> Becomes RFA/UFA
        </em>
      </div>
      <div className="cx-scroll">
        <table className="cx-table">
          <thead>
            <tr>
              <th className="is-name">Player</th>
              <th>Age</th>
              <th>Cap hit</th>
              {seasons.map((c) => (
                <th key={c.season} className="is-season">{shortSeason(c.season)}</th>
              ))}
            </tr>
          </thead>
          {groups.map((g) => (
            <tbody key={g.key} className={`is-${g.key}`}>
              <tr className="cx-group">
                <td colSpan={3 + seasons.length}>{g.label} <small>{g.rows.length}</small></td>
              </tr>
              {g.rows.map((r) => {
                const pending = r.pending_july1 || (num(r.years_remaining) || 0) <= 0;
                return (
                  <tr key={r.player_id || r.name} className={pending ? "is-pending" : ""}>
                    <td className="is-name">
                      <strong>{r.name}</strong>
                      <small>{r.position}{r.clause ? ` · ${r.clause}` : ""}{r.two_way ? " · two-way" : ""}</small>
                    </td>
                    <td className="is-num">{r.age ?? "—"}</td>
                    <td className="is-num">
                      {pending ? <span className="cx-muted">expiring</span> : money2(r.cap_hit)}
                      {!pending && capV > 0 && num(r.cap_hit) ? <small>{((num(r.cap_hit) / capV) * 100).toFixed(1)}%</small> : null}
                    </td>
                    {seasons.map((c, k) => {
                      const cell = cellFor(r, k);
                      if (cell.kind === "none") return <td key={c.season} className="cx-cell" />;
                      if (cell.kind === "free") {
                        return (
                          <td key={c.season} className="cx-cell">
                            <span className={`cx-free is-${cell.rights.toLowerCase()}`} title={cell.est ? `Estimated new deal ${money2(cell.est)}` : undefined}>
                              {cell.rights}
                              {cell.est ? <small> ~{money(cell.est)}</small> : null}
                            </span>
                          </td>
                        );
                      }
                      return (
                        <td key={c.season} className="cx-cell">
                          <span className={`cx-bar is-${cell.kind}`}>{cell.v != null ? cell.v.toFixed(2) : ""}</span>
                        </td>
                      );
                    })}
                  </tr>
                );
              })}
            </tbody>
          ))}
          <tfoot>
            <tr>
              <td colSpan={3}>Committed</td>
              {seasons.map((c) => <td key={c.season}>{money(c.committed)}</td>)}
            </tr>
            <tr className="is-sub">
              <td colSpan={3}>Ceiling{seasons.some((c) => c.projected_cap) ? " (later years projected)" : ""}</td>
              {seasons.map((c) => <td key={c.season}>{money(c.cap)}</td>)}
            </tr>
            <tr className="is-open">
              <td colSpan={3}>Uncommitted · players signed</td>
              {seasons.map((c) => <td key={c.season}>{money(c.space)} <small>· {c.players}</small></td>)}
            </tr>
          </tfoot>
        </table>
      </div>
    </section>
  );
}

function PositionLedger({ byPosition, contracts, payroll, league = [], teamCount = 32 }) {
  const rows = byPosition || [];
  if (!rows.length) return null;
  const onBooks = (contracts || []).filter((r) => (r.level || "NHL") === "NHL" && !r.pending_july1 && (num(r.years_remaining) || 0) > 0);
  const payV = m(payroll) || rows.reduce((a, r) => a + (m(r.total) || 0), 0) || 1;
  return (
    <section className="cx-block">
      <div className="cx-h"><span>Spending by position</span>{(league || []).length ? <em>League rank: 1st = biggest spender of {teamCount}</em> : null}</div>
      <table className="cx-mini">
        <thead>
          <tr><th /><th>Total</th><th>Share</th><th>League</th><th>Players</th><th>Avg age</th><th>Expire 1 yr</th></tr>
        </thead>
        <tbody>
          {POS_GROUPS.map((g) => {
            const r = rows.find((x) => x.group === g.key) || {};
            const list = onBooks.filter((c) => posGroup(c) === g.key);
            const ages = list.map((c) => num(c.age)).filter((a) => a != null);
            const avgAge = ages.length ? (ages.reduce((a, b) => a + b, 0) / ages.length).toFixed(1) : "—";
            const exp1 = list.filter((c) => num(c.years_remaining) === 1).length;
            const lg = (league || []).find((x) => x.group === g.key);
            const vsAvg = lg ? (m(lg.total) || 0) - (m(lg.league_avg) || 0) : null;
            return (
              <tr key={g.key} className={`is-${g.key}`}>
                <th>{g.label}</th>
                <td>{money(r.total)}</td>
                <td>{(((m(r.total) || 0) / payV) * 100).toFixed(0)}%</td>
                <td title={lg ? `League average ${money(lg.league_avg)} · range ${money(lg.league_min)}–${money(lg.league_max)}` : ""}>
                  {lg ? <>{ordinal(lg.rank)}<small className={vsAvg >= 0 ? "is-up" : "is-down"}> {vsAvg >= 0 ? "+" : "−"}{money(Math.abs(vsAvg))}</small></> : "—"}
                </td>
                <td>{r.count ?? list.length}</td>
                <td>{avgAge}</td>
                <td className={exp1 >= 3 ? "is-warn" : ""}>{exp1}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </section>
  );
}

function CapGrowth({ history, contracts, commitments }) {
  const h = (history || []).slice(-6);
  if (!h.length) return null;
  const max = Math.max(...h.map((x) => num(x.upper) || 0), 1);
  const min = Math.min(...h.map((x) => num(x.lower) || num(x.upper) || 0)) * 0.8;
  const top = [...(contracts || [])].filter((r) => (r.level || "NHL") === "NHL" && !r.pending_july1 && (num(r.years_remaining) || 0) > 1).sort((a, b) => (num(b.cap_hit) || 0) - (num(a.cap_hit) || 0))[0];
  const c0 = (commitments || [])[0];
  const cN = (commitments || [])[Math.min((num(top?.years_remaining) || 1) - 1, (commitments || []).length - 1)];
  return (
    <section className="cx-block">
      <div className="cx-h"><span>League cap growth</span></div>
      <div className="cx-growth">
        {h.map((x) => {
          const up = num(x.upper) || 0;
          const lo = num(x.lower);
          return (
            <div key={x.season} className={`cx-gcol${x.is_current ? " is-now" : ""}${x.projected ? " is-proj" : ""}`} title={`${x.season}: ceiling ${money(up)}${lo != null ? `, floor ${money(lo)}` : ""}`}>
              <b>{money(up).replace(/\.\dM$/, "M")}</b>
              <span className="cx-gtrack">
                <i style={{ height: `${((up - min) / (max - min || 1)) * 100}%` }} />
                {lo != null ? <u style={{ bottom: `${((lo - min) / (max - min || 1)) * 100}%` }} /> : null}
              </span>
              <small>{shortSeason(x.season)}</small>
            </div>
          );
        })}
      </div>
      {top && c0 && cN && num(c0.cap) && num(cN.cap) ? (
        <p className="cx-note">
          {top.name}'s {money2(top.cap_hit)} is {((num(top.cap_hit) / num(c0.cap)) * 100).toFixed(1)}% of the cap now and about{" "}
          {((num(top.cap_hit) / num(cN.cap)) * 100).toFixed(1)}% by {shortSeason(cN.season)} as the ceiling rises.
        </p>
      ) : null}
    </section>
  );
}

/** Try signings and departures against the real books before committing to anything. */
function CapSandbox({ contracts, commitments, cap, capSpace, rosterCount, rosterMax, minSalary, capChange, capChangePercent }) {
  const [adds, setAdds] = useState([{ id: 1, label: "", aav: "", years: "3" }]);
  const [cuts, setCuts] = useState([]);
  const onBooks = (contracts || []).filter((r) => (r.level || "NHL") === "NHL" && !r.pending_july1 && (num(r.years_remaining) || 0) > 0);
  const rows = (commitments || []).slice(0, 5);
  const addList = adds.map((a) => ({ ...a, aavN: Math.max(0, parseFloat(a.aav) || 0), yrs: Math.max(1, Math.min(8, parseInt(a.years, 10) || 1)) })).filter((a) => a.aavN > 0);
  const cutList = cuts.map((id) => onBooks.find((c) => String(c.player_id || c.id) === String(id))).filter(Boolean);
  const nowDelta = addList.reduce((t, a) => t + a.aavN, 0) - cutList.reduce((t, c) => t + (m(c.cap_hit) || 0), 0);
  const spaceNow = capSpace != null ? capSpace - nowDelta : null;
  const rosterAfter = rosterCount != null ? rosterCount + addList.length - cutList.length : null;
  const openAfter = rosterAfter != null ? Math.max(0, (rosterMax || 23) - rosterAfter) : null;
  const perSpot = spaceNow != null && openAfter ? spaceNow / openAfter : null;
  const years = rows.map((r, k) => {
    const add = addList.filter((a) => a.yrs > k).reduce((t, a) => t + a.aavN, 0);
    const cut = cutList.filter((c) => (num(c.years_remaining) || 0) > k).reduce((t, c) => t + (m(c.cap_hit) || 0), 0);
    const committed = (m(r.committed) || 0) + add - cut;
    const capY = m(r.cap) || cap || 0;
    return { season: r.season, committed, space: capY - committed, base: m(r.space) };
  });
  const setAdd = (id, k, v) => setAdds((list) => list.map((a) => (a.id === id ? { ...a, [k]: v } : a)));
  return (
    <section className="cx-block cx-sandbox">
      <div className="cx-h"><span>Signing sandbox</span><em>Nothing here is signed. It only does the math.</em></div>
      <div className="cx-sb-grid">
        <div className="cx-sb-col">
          <h4>Bring in</h4>
          {adds.map((a) => (
            <div key={a.id} className="cx-sb-row">
              <input placeholder="Player (optional)" value={a.label} onChange={(e) => setAdd(a.id, "label", e.target.value)} />
              <label><span>$M AAV</span><input type="number" min="0" step="0.25" value={a.aav} onChange={(e) => setAdd(a.id, "aav", e.target.value)} /></label>
              <label><span>Years</span><input type="number" min="1" max="8" value={a.years} onChange={(e) => setAdd(a.id, "years", e.target.value)} /></label>
              <button type="button" className="cx-sb-x" onClick={() => setAdds((list) => (list.length > 1 ? list.filter((x) => x.id !== a.id) : [{ ...a, label: "", aav: "" }]))} aria-label="Remove">×</button>
            </div>
          ))}
          <button type="button" className="cx-sb-add" onClick={() => setAdds((list) => [...list, { id: Date.now(), label: "", aav: "", years: "2" }])}>+ Another signing</button>
          {minSalary ? <small className="cx-sb-hint">League minimum {money2(minSalary)}</small> : null}
        </div>
        <div className="cx-sb-col">
          <h4>Move out</h4>
          <select value="" onChange={(e) => { const v = e.target.value; if (v) setCuts((list) => (list.includes(v) ? list : [...list, v])); }}>
            <option value="">Trade or buy out…</option>
            {onBooks.filter((c) => !cuts.includes(String(c.player_id || c.id))).map((c) => (
              <option key={c.player_id || c.id} value={String(c.player_id || c.id)}>{c.name} · {money2(c.cap_hit)} × {c.years_remaining}</option>
            ))}
          </select>
          <ul className="cx-sb-cuts">
            {cutList.map((c) => (
              <li key={c.player_id || c.id}>
                <span>{c.name}</span><b>−{money2(c.cap_hit)}</b>
                <button type="button" onClick={() => setCuts((list) => list.filter((x) => x !== String(c.player_id || c.id)))} aria-label="Undo">×</button>
              </li>
            ))}
          </ul>
          <small className="cx-sb-hint">Buyouts leave dead cap; this treats the player as fully off the books.</small>
        </div>
        <div className="cx-sb-col cx-sb-out">
          <h4>Result</h4>
          <dl>
            <dt>Cap space now</dt>
            <dd className={spaceNow != null && spaceNow < 0 ? "is-bad" : ""}>
              {spaceNow != null ? money(spaceNow) : "—"}
              <CapSeasonGrowth change={capChange} percent={capChangePercent} compact />
            </dd>
            <dt>Roster</dt><dd>{rosterAfter != null ? `${rosterAfter} / ${rosterMax || 23}` : "—"}</dd>
            <dt>Per open spot</dt><dd>{perSpot != null ? money2(perSpot) : openAfter === 0 ? "Roster full" : "—"}</dd>
          </dl>
          {years.length ? (
            <table className="cx-mini">
              <thead><tr><th>Season</th><th>Committed</th><th>Space</th></tr></thead>
              <tbody>
                {years.map((y) => (
                  <tr key={y.season}>
                    <th>{shortSeason(y.season)}</th>
                    <td>{money(y.committed)}</td>
                    <td className={y.space < 0 ? "is-bad" : ""}>{money(y.space)}{y.base != null && Math.abs(y.space - y.base) > 0.005 ? <small> ({y.space - y.base >= 0 ? "+" : "−"}{money(Math.abs(y.space - y.base))})</small> : null}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : null}
        </div>
      </div>
    </section>
  );
}

export default function CapReportBoard({ franchiseState = {}, eventData = {}, onContinue, onBack }) {
  const raw = pickFranchiseData(franchiseState, eventData, ["salary_cap", "cap", "offseason.salary_cap"]) || {};

  const report = useMemo(() => pickCapReport({ salary_cap: raw }, franchiseState), [franchiseState, raw]);
  const capPayload = raw?.cap_report || raw?.capReport || {};
  const d = capPayload?.details || {};
  const serverContracts = Array.isArray(d.contracts) ? d.contracts : [];
  const [tabRaw, setTab] = useState("overview");
  // Older saves/servers: build the contract table, position split and commitments from the roster's own contracts.
  const rosterRows = Array.isArray(franchiseState?.roster) ? franchiseState.roster : [];
  const capForPct = m(pickCapReport({ salary_cap: raw }, franchiseState)?.currentCap) || 0;
  const fallback = useMemo(() => {
    if (serverContracts.length || !rosterRows.length) return null;
    const rows = rosterRows
      .filter((p) => p && p.contract)
      .map((p) => {
        const c = p.contract || {};
        const hit = num(c.cap_hit ?? c.aav ?? c.salary) || 0;
        const yrs = num(c.years_remaining ?? c.years ?? c.term);
        return {
          ...p,
          player_id: p.id || p.player_id,
          name: p.name,
          position: p.position,
          age: p.age,
          ovr: num(p.ovr),
          cap_hit: hit,
          cap_pct: capForPct > 0 ? (hit / capForPct) * 100 : null,
          years_remaining: yrs,
          expiry_year: num(c.expiry_year ?? c.expiry),
          rights: c.rights_status || c.rights || "",
          clause: c.clause_active ? c.clause_display || c.clause || "" : "",
          entry_level: Boolean(c.is_entry_level),
          two_way: Boolean(c.two_way),
          level: "NHL",
        };
      })
      .filter((r) => r.cap_hit > 0);
    if (!rows.length) return null;
    const byPosition = POS_GROUPS.map((g) => {
      const list = rows.filter((r) => posGroup(r) === g.key);
      const total = list.reduce((a, r) => a + r.cap_hit, 0);
      const top = [...list].sort((a, b) => b.cap_hit - a.cap_hit)[0];
      return { group: g.key, total, count: list.length, avg: list.length ? total / list.length : 0, top: top ? `${top.name} ${money2(top.cap_hit)}` : "" };
    });
    const firstYear = parseInt(String(seasonLabel(franchiseState) || "").slice(0, 4), 10);
    const commitments = [0, 1, 2, 3, 4].map((k) => {
      const committed = rows.filter((r) => (r.years_remaining || 0) > k).reduce((a, r) => a + r.cap_hit, 0);
      const y = Number.isFinite(firstYear) ? firstYear + 1 + k : null;
      return { season: y ? `${y}-${y + 1}` : `Year ${k + 1}`, committed, cap: capForPct, space: capForPct - committed };
    });
    return { rows, byPosition, commitments };
  }, [serverContracts.length, rosterRows, capForPct, franchiseState]);
  const contracts = serverContracts.length ? serverContracts : fallback ? fallback.rows : [];

  const currentCap = m(report.currentCap) || 0;
  const payroll = m(report.userTeam.payroll) || 0;
  const capSpace = m(report.userTeam.capSpace);
  const floor = m(d.floor ?? capPayload?.user_team?.floor);
  const capSeason = seasonCapLabel(franchiseState, report.season);
  const currentSeason = seasonLabel(franchiseState);
  const teamName = report.userTeam.teamName || "Your club";
  const abbrev = capPayload?.user_team?.abbrev || "";
  const teamLogo = logoFor(teamName, abbrev);
  const rank = d.cap_space_rank;
  const teamCount = d.league_team_count || (d.league_table || []).length;
  const change = m(report.capChange);

  // What the cap means for this club -- every line is derived from payload numbers.
  const meaning = [];
  const minSalary = m(d.league_min_salary);
  if (change != null && Math.abs(change) > 0.0001) {
    meaning.push(
      change > 0
        ? `The ceiling rose ${formatCapChange(change)} (${formatCapPercent(report.capChangePercent)})${
            minSalary ? `, the price of ${Math.floor(change / minSalary)} league-minimum deals at ${money2(minSalary)}` : ""
          }.`
        : `The ceiling fell ${formatCapChange(change)} (${formatCapPercent(report.capChangePercent)}); every club loses room.`
    );
  }
  const rosterCount = num(d.roster_count);
  const rosterMax = num(d.roster_max) || 23;
  if (capSpace != null && rosterCount != null) {
    const open = Math.max(0, rosterMax - rosterCount);
    meaning.push(
      open > 0
        ? `${rosterCount} of ${rosterMax} roster spots are filled. ${money(capSpace)} across ${open} open spot${open === 1 ? "" : "s"} is ${money2(capSpace / open)} per signing.`
        : `The roster is full at ${rosterCount}/${rosterMax}; new money means moving a contract out.`
    );
  }
  if (rank && d.league_avg_cap_space != null && capSpace != null) {
    const diff = capSpace - m(d.league_avg_cap_space);
    meaning.push(
      `${ordinal(rank)} most cap space of ${teamCount}, ${money(Math.abs(diff))} ${diff >= 0 ? "above" : "below"} the league average of ${money(d.league_avg_cap_space)}.`
    );
  }
  if (floor != null && payroll) {
    const gap = payroll - floor;
    meaning.push(
      gap >= 0
        ? `Payroll sits ${money(gap)} above the ${money(floor)} floor.`
        : `Payroll is ${money(-gap)} under the ${money(floor)} floor; you must add salary before opening night.`
    );
  }
  const nextCommit = (d.commitments || [])[1];
  if (nextCommit) {
    meaning.push(
      `${money(nextCommit.committed)} is already committed for ${shortSeason(nextCommit.season)} (${nextCommit.players} players) against a projected ${money(nextCommit.cap)} cap.`
    );
  }
  if (d.contract_count != null) {
    meaning.push(`${d.contract_count} of ${d.contract_max || 50} standard player contracts used.`);
  }

  // Obligations first, observations second. Severity drives the order and colour.
  const expNow = Array.isArray(d.expiring_now) ? d.expiring_now : [];
  const rfas = expNow.filter((r) => String(r.rights || "").toUpperCase() === "RFA");
  const ufas = expNow.filter((r) => String(r.rights || "").toUpperCase() !== "RFA");
  const rfaEst = rfas.reduce((a, r) => a + (m(r.est_aav) || 0), 0);
  const signedNext = num(d.signed_next_count);
  const openSpots = rosterCount != null ? Math.max(0, rosterMax - rosterCount) : null;
  const fillSpots = signedNext != null ? Math.max(0, rosterMax - signedNext - rfas.length) : openSpots;
  const realRoom = capSpace != null ? capSpace - rfaEst - (fillSpots || 0) * (minSalary || 0.85) : null;
  const obligations = [];
  if (capSpace != null && capSpace < 0) obligations.push({ tone: "bad", label: "Over the ceiling", value: money(-capSpace), note: "Salary has to come off before opening night." });
  if (floor != null && payroll && payroll < floor) obligations.push({ tone: "bad", label: "Below the salary floor", value: money(floor - payroll), note: `Payroll must reach ${money(floor)} by opening night.` });
  if (d.contract_count != null) {
    const max = d.contract_max || 50;
    const over = d.contract_count > max;
    obligations.push({ tone: over ? "bad" : d.contract_count >= max - 3 ? "warn" : "ok", label: over ? "Contract limit exceeded" : "Standard contracts", value: `${d.contract_count} / ${max}`, note: over ? "Release, trade or bury contracts to get back under 50." : `${Math.max(0, max - d.contract_count)} slots free for signings and ELCs.` });
  }
  if (expNow.length) obligations.push({ tone: "warn", label: "Expiring this summer", value: String(expNow.length), note: `${rfas.length} RFA${rfas.length === 1 ? "" : "s"} (~${money(rfaEst)} to keep) · ${ufas.length} UFA${ufas.length === 1 ? "" : "s"}` });
  if (openSpots != null) obligations.push({ tone: openSpots > 0 ? "info" : "ok", label: "Roster spots open", value: String(openSpots), note: `${rosterCount} of ${rosterMax} on the roster${signedNext != null ? `, ${signedNext} signed for next season` : ""}.` });
  if (change != null && Math.abs(change) > 0.0001) obligations.push({ tone: "info", label: change > 0 ? "Cap went up" : "Cap went down", value: formatCapChange(change), note: `${formatCapPercent(report.capChangePercent)} from ${money(report.previousCap)}.` });
  const assessment =
    capSpace != null && capSpace < 0 ? "Over the ceiling. Moving a contract out comes before anything else."
      : floor != null && payroll && payroll < floor ? `Below the floor by ${money(floor - payroll)}: that money has to be spent before opening night.`
        : realRoom != null && realRoom < 2 ? "Re-signing your RFAs and filling the roster uses up nearly all of the space."
          : realRoom != null && realRoom >= 8 ? "Real room for a top player even after the RFAs are re-signed."
            : realRoom != null ? "Room for depth or one mid-range signing after the RFAs."
              : "";


  const tabs = [
    ["overview", "Cap ledger"],
    contracts.length ? ["contracts", `Contracts · ${contracts.length}`] : null,
    d.expiring_now || d.expiring_next ? ["decisions", "Key decisions"] : null,
    ["sandbox", "Signing sandbox"],
    asArrayLen(d.league_table) ? ["league", "League cap space"] : null,
  ].filter(Boolean);
  const tab = tabs.some(([k]) => k === tabRaw) ? tabRaw : "overview";

  return (
    <section className="capr2-root">
      <header className="capr2-top">
        <span
          role="button"
          tabIndex={0}
          className="capr2-back"
          onClick={onBack}
          onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && onBack?.()}
        >
          ← Back
        </span>
        <div className="capr2-top-mid">
          <div className="capr2-top-name" role="heading" aria-level={1}>Cap report</div>
          <span>Offseason · {capSeason || "next season"} league year</span>
        </div>
        <div className="capr2-top-season">
          <span>Season</span>
          <b>{currentSeason || "Current"}</b>
        </div>
      </header>

      <main className="capr2-main">
        <section className="cx-statement">
          <div className="cx-st-main">
            <div className="cx-st-id">
              <TeamLogoBadge teamLogo={teamLogo} teamName={teamName} size={52} variant="badge" />
              <div>
                <strong>{teamName}</strong>
                <span>{capSeason || "Next season"} payroll position{rank ? ` · ${ordinal(rank)} of ${teamCount} in cap space` : ""}</span>
              </div>
            </div>
            <div className="cx-st-figs">
              <div className={`cx-fig is-main${capSpace != null && capSpace < 0 ? " is-bad" : ""}`}>
                <span>Cap space</span>
                <b>{money(capSpace)}</b>
                <CapSeasonGrowth change={change} percent={report.capChangePercent} />
              </div>
              <div className="cx-fig">
                <span>Committed</span>
                <b>{money(payroll)}</b>
              </div>
              <div className="cx-fig">
                <span>Ceiling</span>
                <b>{money(currentCap)}</b>
              </div>
              <div className={`cx-fig${floor != null && payroll < floor ? " is-bad" : ""}`}>
                <span>Floor</span>
                <b>{floor != null ? money(floor) : "—"}</b>
              </div>
              {realRoom != null ? (
                <div className={`cx-fig${realRoom < 0 ? " is-bad" : ""}`} title="Cap space minus estimated RFA re-signings and filling the rest of the roster at the league minimum">
                  <span>Realistic room</span>
                  <b>{money(realRoom)}</b>
                  <CapSeasonGrowth change={change} percent={report.capChangePercent} />
                </div>
              ) : null}
            </div>
            {assessment ? <p className="cx-assess">{assessment}</p> : null}
            <CapMeter cap={currentCap} floor={floor} payroll={payroll} byPosition={d.by_position} />
          </div>
          <aside className="cx-obl">
            <div className="cx-h"><span>Before opening night</span></div>
            <ul>
              {obligations.map((o) => (
                <li key={o.label} className={`is-${o.tone}`}>
                  <div>
                    <strong>{o.label}</strong>
                    <small>{o.note}</small>
                  </div>
                  <b>{o.value}</b>
                </li>
              ))}
            </ul>
          </aside>
        </section>

        <nav className="capr2-tabs" role="tablist" aria-label="Cap report sections">
          {tabs.map(([key, label]) => (
            <button
              key={key}
              type="button"
              role="tab"
              aria-selected={tab === key}
              className={`capr2-tab${tab === key ? " is-on" : ""}`}
              onClick={() => setTab(key)}
            >
              {label}
            </button>
          ))}
        </nav>

        <div className={`capr2-panel is-${tab}`}>
          {tab === "overview" ? (
            <div className="cx-ledger">
              {contracts.length ? (
                <ContractHorizon contracts={contracts} commitments={d.commitments || fallback?.commitments} cap={currentCap} />
              ) : (
                <p className="capr2-plain">
                  The full contract breakdown is not in this save's cap report yet. It is built when the salary-cap stage runs on the updated server.
                </p>
              )}
              <div className="cx-rail">
                <PositionLedger byPosition={d.by_position || fallback?.byPosition} contracts={contracts} payroll={payroll} league={d.position_league} teamCount={teamCount} />
                <CapGrowth history={d.cap_history} contracts={contracts} commitments={d.commitments || fallback?.commitments} />
                <Obligations
                  obligations={d.obligations}
                  deadCap={report.userTeam.deadCap}
                  retained={report.userTeam.retainedSalary}
                  bonus={report.userTeam.bonusOverages}
                />
              </div>
            </div>
          ) : null}
          {tab === "contracts" ? <ContractTable contracts={contracts} cap={currentCap} /> : null}
          {tab === "decisions" ? <Decisions expiringNow={d.expiring_now} expiringNext={d.expiring_next} capSpace={capSpace} /> : null}
          {tab === "sandbox" ? (
            <CapSandbox
              contracts={contracts}
              commitments={d.commitments || fallback?.commitments}
              cap={currentCap}
              capSpace={capSpace}
              capChange={change}
              capChangePercent={report.capChangePercent}
              rosterCount={rosterCount}
              rosterMax={rosterMax}
              minSalary={minSalary}
            />
          ) : null}
          {tab === "league" ? (
            <LeagueTable
              rows={d.league_table}
              cap={currentCap}
              rank={rank}
              teamCount={teamCount}
              capChange={change}
              capChangePercent={report.capChangePercent}
            />
          ) : null}
        </div>
      </main>

      <footer className="capr2-foot">
        <div className="capr2-foot-next">
          <span>Next stage</span>
          <b>Player development</b>
        </div>
        <button type="button" className="capr2-go" onClick={onContinue}>
          View Development <span aria-hidden="true">→</span>
        </button>
      </footer>
    </section>
  );
}
