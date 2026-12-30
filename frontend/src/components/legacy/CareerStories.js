import React, { useState } from "react";
import { Face, TeamMark } from "../storylines/benchBuzzShared";
import { seasonLabel } from "./legacyApi";
import "../kit/LifeStories.css";

/* Legacy Hall: the storylines that made or broke a career (services/legacy_careers). */

const good = (c) => c.grade >= 3;

export function Chapter({ c, big = false }) {
  return (
    <div className={`crs-chap ${good(c) ? "is-good" : "is-bad"} ${big ? "is-big" : ""}`}>
      <p className="crs-when">{seasonLabel(c.season)}, {c.team}, age {c.age}. <b>{c.title}</b></p>
      <ol>
        <li>{c.start}</li>
        {c.turn ? <li>{c.turn}</li> : null}
        <li><strong>{c.ending}</strong><span>{c.ending_text}</span></li>
      </ol>
      <em>{c.effect}</em>
    </div>
  );
}

export function CareerCard({ row, open }) {
  const [all, setAll] = useState(false);
  const rest = row.chapters.filter((c) => c !== row.defining && !(c.iso === row.defining.iso && c.key === row.defining.key));
  return (
    <article className="crs-card">
      <header>
        <Face row={{ ...row, position: row.pos, team_abbr: row.team }} px={72} />
        <div>
          <h3>{row.title}</h3>
          {open ? <button type="button" className="lfs-name" onClick={() => open(row.player_id)}>{row.name}</button> : <b className="lfs-name">{row.name}</b>}
          <p>{row.line}{row.facts.length ? ` ${row.facts.join(". ")}.` : ""}</p>
        </div>
        <TeamMark teamId={row.team_id} abbr={row.team} />
      </header>
      <Chapter c={row.defining} big />
      {rest.length ? (
        <button type="button" className="crs-more" aria-expanded={all} onClick={() => setAll((v) => !v)}>
          {all ? "Show less" : `${rest.length} more chapter${rest.length === 1 ? "" : "s"} of his life`}
        </button>
      ) : null}
      {all ? rest.map((c, i) => <Chapter key={i} c={c} />) : null}
    </article>
  );
}

export default function CareerStories({ d, open }) {
  const [who, setWho] = useState(d.ours.length ? "ours" : "league");
  const [kind, setKind] = useState("all");
  const rows = d[who].filter((r) => kind === "all" || (kind === "up") === good(r.defining));
  return (
    <section className="lfs crs">
      <header className="lfs-head">
        <h2>The stories that shaped careers</h2>
        <div role="group" aria-label="Whose careers">
          {[["ours", "This club"], ["league", "Other clubs"]].map(([k, l]) => (
            <button key={k} type="button" aria-pressed={who === k} className={who === k ? "is-on" : ""} onClick={() => setWho(k)}>{l}</button>
          ))}
        </div>
        <select aria-label="Which careers" value={kind} onChange={(e) => setKind(e.target.value)}>
          <option value="all">All careers</option>
          <option value="up">Made by it</option>
          <option value="down">Hurt by it</option>
        </select>
      </header>
      {rows.length ? <div className="crs-grid">{rows.map((r) => <CareerCard key={r.player_id} row={r} open={open} />)}</div>
        : <p className="lfs-none">Nothing here yet. Careers appear once a player's storyline has ended.</p>}
    </section>
  );
}
