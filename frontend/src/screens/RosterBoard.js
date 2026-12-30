import React, { useEffect, useRef, useState } from "react";
import {
  ATTR_SEARCH_OPTIONS,
  POS_GROUPS,
  ROSTER_VIEWS,
  attrLabel,
  boardColumns,
  posGroup,
  unitLines,
} from "./rosterRegister";

import { getOverallModifierBadge, getSeasonGrowth } from "../utils/playerOverall";
import "./overallChange.css";

/*
 * Roster board (2026-12-21).
 * Reads top to bottom: whose club is this -> which players -> what about them -> the list.
 * Skaters and goalies sit in their own groups so every number has a real column heading.
 * Styling: game.css, "Roster screen" block (.rs-*).
 */

const ovrTier = (n) => (n >= 90 ? "s" : n >= 85 ? "a" : n >= 80 ? "b" : n >= 75 ? "c" : "d");
/** Overall, with the temporary change on its corner. The reason is in the player dossier. */
function Ovr({ player, value }) {
  const change = getOverallModifierBadge(player);
  return (
    <span className={`rs-ovr tier-${ovrTier(value)}`}>
      {value || "—"}
      {change ? <i className={`ovr-change ${change[0] === "+" ? "is-up" : "is-down"}`} aria-label={`${change} right now`}>{change}</i> : null}
    </span>
  );
}
/** Overall points gained or lost since the season started. */
function Growth({ player }) {
  const g = getSeasonGrowth(player);
  return (
    <span className="rs-cell rs-growth">
      <small>Growth</small>
      {g ? (
        <b role="img" className={g > 0 ? "is-up" : "is-down"} aria-label={`${g > 0 ? "Up" : "Down"} ${Math.abs(g)} overall this season`} title={`${g > 0 ? "Up" : "Down"} ${Math.abs(g)} overall this season`}>
          <i>{g > 0 ? "+" : "−"}</i>
          {Math.abs(g)}
        </b>
      ) : <b className="is-same" title="No change this season">—</b>}
    </span>
  );
}
const whole = (v) => Math.round(Number(v) || 0);

export function RosterTop({ crest, teamStyle, title, orgOptions, orgValue, onOrgChange, facts, attention, attentionOn, onAttention, children }) {
  return (
    <header className="rs-top" style={teamStyle}>
      <div className="rs-crest">{crest}</div>
      <div className="rs-title">
        {orgOptions ? (
          <select className="rs-team" aria-label="Choose a club" value={orgValue} onChange={onOrgChange}>
            {orgOptions.map((o) => (
              <option key={o.value} value={o.value}>{o.label}</option>
            ))}
          </select>
        ) : (
          <h1 className="rs-team">{title}</h1>
        )}
      </div>
      <dl className="rs-facts">
        {facts.map((f) => (
          <div key={f.label} className={f.tone ? `is-${f.tone}` : ""} title={f.hint || undefined}>
            <dt>{f.label}</dt>
            <dd>{f.value}</dd>
          </div>
        ))}
      </dl>
      {attention || attentionOn ? (
        <button type="button" className={`rs-alert${attentionOn ? " is-on" : ""}`} aria-pressed={attentionOn} onClick={onAttention}>
          <b>{attention}</b>
          <span>{attentionOn ? "Show everyone" : attention === 1 ? "needs attention" : "need attention"}</span>
        </button>
      ) : null}
      {children}
    </header>
  );
}

export function Segments({ label, options, value, onChange, className = "" }) {
  return (
    <div className={`rs-seg ${className}`} role="group" aria-label={label}>
      {options.map((o) => (
        <button key={o.value} type="button" className={value === o.value ? "is-on" : ""} aria-pressed={value === o.value} onClick={() => onChange(o.value)}>
          {o.label}
          {o.count != null ? <small>{o.count}</small> : null}
        </button>
      ))}
    </div>
  );
}

export function RosterFilters({ search, onSearch, slot, slotOptions, onSlot, sortKey, sortOptions, onSort, attrKey, onAttr, attrMin, onAttrMin, active, onClear }) {
  const [open, setOpen] = useState(false);
  const box = useRef(null);
  useEffect(() => {
    if (!open) return undefined;
    const away = (e) => {
      if (!box.current?.contains(e.target)) setOpen(false);
    };
    const esc = (e) => {
      if (e.key !== "Escape") return;
      e.stopPropagation();
      setOpen(false);
    };
    document.addEventListener("mousedown", away);
    document.addEventListener("keydown", esc, true);
    return () => {
      document.removeEventListener("mousedown", away);
      document.removeEventListener("keydown", esc, true);
    };
  }, [open]);
  const ph = attrKey === "ht" ? "190" : attrKey === "wt" ? "95" : "80";
  return (
    <div className="rs-filters" ref={box}>
      <button type="button" className={`rs-filters__open${active ? " is-on" : ""}`} aria-expanded={open} onClick={() => setOpen((v) => !v)}>
        Filters{active ? ` (${active})` : ""}
      </button>
      {open ? (
        <div className="rs-filters__panel">
          <label>
            <span>Name or player type on this list</span>
            <input value={search} onChange={(e) => onSearch(e.target.value)} placeholder="e.g. sniper" />
          </label>
          <label>
            <span>Exact position</span>
            <select value={slot} onChange={(e) => onSlot(e.target.value)}>
              {slotOptions.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
            </select>
          </label>
          <label>
            <span>Attribute</span>
            <select value={attrKey} onChange={(e) => onAttr(e.target.value)}>
              {ATTR_SEARCH_OPTIONS.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
            </select>
          </label>
          {attrKey ? (
            <label>
              <span>{attrLabel(attrKey)} at least</span>
              <input type="number" inputMode="numeric" min="0" value={attrMin} placeholder={ph} onChange={(e) => onAttrMin(e.target.value)} />
            </label>
          ) : null}
          <label>
            <span>Sort by</span>
            <select value={sortKey} onChange={(e) => onSort(e.target.value)}>
              {sortOptions.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
            </select>
          </label>
          <div className="rs-filters__end">
            <button type="button" onClick={onClear}>Clear</button>
            <button type="button" className="is-main" onClick={() => setOpen(false)}>Done</button>
          </div>
        </div>
      ) : null}
    </div>
  );
}

export function RosterViews({ value, onChange, withLines }) {
  return (
    <nav className="rs-views" aria-label="What to show about each player">
      {ROSTER_VIEWS.filter((v) => withLines || !["depth", "usage"].includes(v.id)).map((v) => (
        <button key={v.id} type="button" className={value === v.id ? "is-on" : ""} aria-current={value === v.id ? "page" : undefined} onClick={() => onChange(v.id)}>
          {v.label}
        </button>
      ))}
    </nav>
  );
}

const Row = React.memo(function Row({ player, columns, ctx, selected, onOpen, renderFace, renderFlag, renderBadges, style, note, flat }) {
  const group = posGroup(player.position);
  const ovr = whole(player.ovr);
  const pot = whole(player.potentialScore);
  const goalieInFlat = flat && group === "Goalies";
  return (
    <button
      type="button"
      className={`rs-row${selected ? " is-on" : ""}${goalieInFlat ? " is-mixed" : ""}`}
      style={style}
      data-player={player.key}
      onClick={() => onOpen(player)}
    >
      <span className="rs-who">
        <span className="rs-face">{renderFace(player)}</span>
        <span className="rs-id">
          <strong>{player.name}</strong>
          <span className="rs-meta">
            {renderFlag(player)}
            <span className={note ? "is-note" : ""}>{note || ctx.meta(player)}</span>
          </span>
        </span>
        {renderBadges(player)}
      </span>
      <span className={`rs-pos is-${group.toLowerCase()}`}>{player.position}</span>
      <Ovr player={player} value={ovr} />
      <Growth player={player} />
      <span className="rs-cell rs-pot">
        <small>Potential</small>
        {pot > ovr ? <b>{pot}</b> : <b className="is-peak">At peak</b>}
      </span>
      {columns.map((c) => {
        const cell = c.cell(player, ctx) || {};
        const v = cell.v === 0 || cell.v ? cell.v : "—";
        return (
          <span key={c.key} className={`rs-cell${c.text ? " is-words" : ""}${cell.tone ? ` tone-${cell.tone}` : ""}${v === "—" ? " is-none" : ""}`}>
            <small>{c.label}</small>
            <b>{v}</b>
            {cell.sub ? <em>{cell.sub}</em> : null}
          </span>
        );
      })}
    </button>
  );
});

function HeadCell({ label, sort, sortKey, onSort, className = "" }) {
  if (!sort) return <span className={className}>{label}</span>;
  const base = String(sortKey).replace(/_rev$/, "");
  const on = base === sort;
  const reversed = on && sortKey !== base;
  const up = sort.endsWith("_asc") !== reversed;
  return (
    <button type="button" className={`${className}${on ? " is-on" : ""}`} title={`Sort by ${label}`} onClick={() => onSort(on && !reversed ? `${sort}_rev` : sort)}>
      {label}
      {on ? <i aria-hidden="true">{up ? "▲" : "▼"}</i> : null}
    </button>
  );
}

const noBadges = () => null;

function statsNote(players, ctx) {
  const tally = {};
  players.forEach((p) => {
    const line = ctx.season(p);
    if (line?.from) tally[line.from] = (tally[line.from] || 0) + 1;
  });
  const top = Object.entries(tally).sort((a, b) => b[1] - a[1])[0];
  return top ? top[0] : "";
}

export function RosterList({ players, view, flat, weakest, ctx, sortKey, onSort, selectedKey, onOpen, renderFace, renderFlag, renderBadges, rowStyle, noteFor, extras, attrKey, emptyText, onClear }) {
  if (!players.length) {
    return (
      <div className="rs-empty">
        <strong>No players here</strong>
        <p>{emptyText}</p>
        {onClear ? <button type="button" onClick={onClear}>Clear filters</button> : null}
      </div>
    );
  }
  const groups = flat
    ? [{ name: "All players", rows: players, cols: "Forwards" }]
    : POS_GROUPS.map((name) => ({ name, cols: name, rows: players.filter((p) => posGroup(p.position) === name) })).filter((g) => g.rows.length);
  return (
    <div className={`rs-list${extras ? " has-extras" : ""}${flat ? " is-flat" : ""}`}>
      {groups.map((g) => {
        const columns = boardColumns(view, g.cols === "Goalies", attrKey, ctx.dressed);
        const goalieCols = flat ? boardColumns(view, true, attrKey, ctx.dressed) : null;
        // A goalie in a mixed list keeps the same number of cells, with his own labels on them.
        const padded = goalieCols
          ? columns.map((c, i) => goalieCols[i] || { key: `x${i}`, label: "", cell: () => ({ v: " " }) }).concat(goalieCols.slice(columns.length))
          : null;
        const rated = g.rows.filter((p) => whole(p.ovr));
        const avg = rated.length ? rated.reduce((s, p) => s + Number(p.ovr), 0) / rated.length : 0;
        const years = view === "overview" || view === "stats" ? statsNote(g.rows, ctx) : "";
        return (
          <section key={g.name} className="rs-group" style={{ "--rs-cols": columns.map((c, i) => (goalieCols?.[i]?.key === "rec" ? goalieCols[i].w : c.w)).join(" "), "--rs-n": columns.length }}>
            <div className="rs-head">
              <div className="rs-head__name">
                <HeadCell className="rs-head__title" label={g.name} sort="name_asc" sortKey={sortKey} onSort={onSort} />
                <span>
                  {g.rows.length} · average {avg ? avg.toFixed(1) : "—"}
                  {weakest === g.name ? <b> · weakest group</b> : null}
                  {years && years !== "now" ? ` · stats: ${years}` : ""}
                </span>
              </div>
              <span>Pos</span>
              <HeadCell label="OVR" sort="overall_desc" sortKey={sortKey} onSort={onSort} />
              <HeadCell label="Growth" sort="growth_desc" sortKey={sortKey} onSort={onSort} />
              <HeadCell label="Potential" sort="potential_score_desc" sortKey={sortKey} onSort={onSort} />
              {columns.map((c) => (
                <HeadCell key={c.key} className={c.text ? "is-words" : ""} label={c.label} sort={c.sort} sortKey={sortKey} onSort={onSort} />
              ))}
            </div>
            {g.rows.map((p) => {
              const row = (
                <Row
                  key={p.key}
                  player={p}
                  columns={flat && posGroup(p.position) === "Goalies" ? padded : columns}
                  ctx={ctx}
                  flat={flat}
                  selected={p.key === selectedKey}
                  onOpen={onOpen}
                  renderFace={renderFace}
                  renderFlag={renderFlag}
                  renderBadges={noteFor ? noBadges : renderBadges}
                  style={rowStyle(p)}
                  note={noteFor ? noteFor(p) : ""}
                />
              );
              return extras ? <div className="rs-wrap" key={p.key}>{row}{extras(p)}</div> : row;
            })}
          </section>
        );
      })}
    </div>
  );
}

export function DepthBoard({ linesRoot, players, onOpen, renderFace, rowStyle }) {
  const lines = unitLines(linesRoot?.even_strength || linesRoot?.evenStrength) || unitLines(linesRoot);
  if (!lines) {
    return (
      <div className="rs-empty">
        <strong>No lines saved yet</strong>
        <p>Set your lines once on the Lines screen and they show up here.</p>
      </div>
    );
  }
  const byId = new Map((players || []).map((p) => [String(p.id || p.player_id || p.key), p]));
  const block = (title, rows, fallback, slots) => (
    <section className="rs-depth__block" style={{ "--rs-slots": slots.length }}>
      <h2>{title}</h2>
      {rows.map((line, i) => (
        <div className="rs-depth__line" key={line.id || i}>
          <h3>{fallback(i)}</h3>
          {slots.map((slot) => {
            const p = byId.get(String(line.slots?.[slot] || ""));
            if (!p) return <div className="rs-tile is-open" key={slot}><small>{slot}</small><strong>Open</strong></div>;
            const ovr = whole(p.ovr);
            return (
              <button type="button" className="rs-tile" key={slot} style={rowStyle(p)} onClick={() => onOpen(p)}>
                <span className="rs-face">{renderFace(p)}</span>
                <span className="rs-tile__who"><small>{slot}</small><strong>{p.name}</strong></span>
                <Ovr player={p} value={ovr} />
              </button>
            );
          })}
        </div>
      ))}
    </section>
  );
  return (
    <div className="rs-depth">
      {block("Forwards", lines.forwards || [], (i) => `Line ${i + 1}`, ["LW", "C", "RW"])}
      <div>
        {block("Defence", lines.defense || [], (i) => `Pair ${i + 1}`, ["LD", "RD"])}
        {block("Goal", (lines.goalies || []).slice(0, 1), () => "Goal", Object.keys(lines.goalies?.[0]?.slots || { Starter: "", Backup: "" }))}
      </div>
    </div>
  );
}
