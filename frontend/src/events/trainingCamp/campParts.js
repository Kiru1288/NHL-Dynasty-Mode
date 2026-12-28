import React from "react";
import PlayerHeadshot from "../../components/PlayerHeadshot";
import { TeamLogo } from "../../components/kit";
import { ensurePlayerHeadshotFields } from "../../utils/playerHeadshots";

export const num = (v) => (Number.isFinite(Number(v)) && v !== null && v !== "" ? Number(v) : null);
export const list = (v) => (Array.isArray(v) ? v : []);
export const cash = (v) => (num(v) == null ? "–" : `${Number(v) < 0 ? "-" : ""}$${Math.abs(Number(v)).toFixed(Math.abs(Number(v)) >= 10 ? 1 : 2)}M`);
export const shortDate = (iso) => {
  const d = /^\d{4}-\d{2}-\d{2}/.test(String(iso || "")) ? new Date(`${String(iso).slice(0, 10)}T12:00:00`) : null;
  return d ? d.toLocaleDateString(undefined, { month: "short", day: "numeric" }) : "";
};

export function Face({ row }) {
  return (
    <span className="tc-face">
      <PlayerHeadshot player={ensurePlayerHeadshotFields({ ...row, id: row?.player_id || row?.id, full_name: row?.name })} size="sm" preferPhoto showFlag={false} style={{ "--size": "48px" }} />
    </span>
  );
}

/** Overall change, with an arrow only when it moved. */
export function Change({ value }) {
  const v = num(value);
  if (v == null) return <span className="tc-change">New</span>;
  if (!v) return <span className="tc-change">Same</span>;
  return <span className={`tc-change ${v > 0 ? "is-up" : "is-down"}`}>{v > 0 ? "+" : ""}{v}</span>;
}

/** Player, one line about them, one number. */
export function People({ rows, right, empty }) {
  if (!list(rows).length) return <p className="dk-none">{empty}</p>;
  return (
    <ul className="tc-people">
      {rows.map((p, i) => (
        <li key={`${p.player_id || p.name}-${i}`}>
          <Face row={p} />
          <div><b>{p.name}</b><small>{[p.team?.abbr, p.position, p.age ? `age ${p.age}` : ""].filter(Boolean).join(", ")}</small></div>
          <strong>{right ? right(p) : p.ovr}</strong>
        </li>
      ))}
    </ul>
  );
}

export function Club({ team, children }) {
  return <span className="tc-club"><TeamLogo team={team} /><b>{team?.name || team?.abbr}</b>{children}</span>;
}

export function Box({ title, note, children, wide = false }) {
  return <section className={`tc-box${wide ? " is-wide" : ""}`}><h3>{title}</h3>{note ? <p className="tc-note">{note}</p> : null}{children}</section>;
}
