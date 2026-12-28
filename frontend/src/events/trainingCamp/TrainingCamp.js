import React, { useMemo, useState } from "react";
import { createPortal } from "react-dom";
import { Tabs, TeamLogo } from "../../components/kit";
import SeasonPreview from "./SeasonPreview";
import { Change, Face, cash, list, num, shortDate } from "./campParts";
import "./TrainingCamp.css";

/**
 * Training camp: who has a job, who is fighting for one, and who got better.
 * Data: next_season.training_camp.
 */
const STATUS = { in: "Has a job", fight: "Fighting for a job", extra: "Extra player", farm: "Headed to the AHL" };
const FILTERS = [["all", "Everyone"], ["young", "23 and under"], ["up", "Got better"], ["down", "Got worse"], ["new", "New to the team"]];
const daysBetween = (a, b) => {
  const d = Math.round((Date.parse(String(b || "").slice(0, 10)) - Date.parse(String(a || "").slice(0, 10))) / 86400000);
  return Number.isFinite(d) ? d : null;
};

function Jobs({ depth, players }) {
  return (
    <div className="tc-three">
      {list(depth?.groups).map((g) => {
        const battle = list(depth.battles).find((b) => b.group === g.group);
        const safe = battle ? list(g.locks) : players.filter((p) => p.group === g.group && p.status === "in");
        const spots = num(battle?.open_spots) || Math.max(0, g.slots - list(g.locks).length);
        return (
          <section key={g.group} className="tc-jobs">
            <header><h2>{g.label}</h2><p>{battle ? `${battle.candidates.length} players for ${spots} ${spots === 1 ? "job" : "jobs"}` : g.in_camp < g.slots ? `You need ${g.slots - g.in_camp} more` : "All jobs taken"}</p></header>
            {battle ? (
              <ol className="tc-fight">
                {battle.candidates.map((c, i) => (
                  <li key={c.player_id} className={i < spots ? "is-in" : "is-out"}>
                    <Face row={c} /><div><b>{c.name}</b><small>{i < spots ? "In for now" : "On the outside"}{c.level === "AHL" ? ", from the AHL" : c.arrival ? ", new this summer" : ""}</small></div><strong>{Math.round(c.ovr)}</strong>
                  </li>
                ))}
              </ol>
            ) : <p className="tc-note">Nobody in camp is close enough to push for a spot.</p>}
            <h3>Safe</h3>
            <ul className="tc-safe">{(safe.length ? safe : list(g.locks)).map((p) => <li key={p.player_id}><b>{p.name}</b><span>{Math.round(p.ovr)}</span></li>)}</ul>
          </section>
        );
      })}
    </div>
  );
}

function Report({ rows }) {
  const [show, setShow] = useState("all");
  const up = rows.filter((r) => num(r.change) > 0).length;
  const down = rows.filter((r) => num(r.change) < 0).length;
  const test = { all: () => true, young: (r) => num(r.age) <= 23, up: (r) => num(r.change) > 0, down: (r) => num(r.change) < 0, new: (r) => r.arrival || r.change == null };
  const shown = rows.filter(test[show]).sort((a, b) => (show === "up" ? b.change - a.change : show === "down" ? a.change - b.change : b.ovr - a.ovr));
  if (!rows.length) return <p className="dk-none">Player reports arrive when camp opens.</p>;
  return (
    <>
      <p className="tc-lead"><b>{up} got better</b> since last fall and <b>{down} got worse</b>.</p>
      <Tabs label="Players" items={FILTERS} value={show} onChange={setShow} />
      {shown.length ? (
        <table className="dk-table tc-report">
          <thead><tr><th>Player</th><th>Age</th><th>Overall</th><th>This year</th><th>Room to grow</th><th>Job</th></tr></thead>
          <tbody>{shown.map((r) => {
            const room = Math.max(0, num(r.pot) - num(r.ovr));
            return (
              <tr key={r.player_id}>
                <td><span><Face row={r} /><span><b>{r.name}</b><small>{r.position}{r.arrival ? ", new" : ""}</small></span></span></td>
                <td data-label="Age">{r.age ?? "–"}</td>
                <td data-label="Overall"><b>{r.ovr}</b></td>
                <td data-label="This year"><Change value={r.change} /></td>
                <td data-label="Room to grow"><span className="tc-room"><i><i style={{ width: `${Math.min(100, room * 6)}%` }} /></i>{room ? `Can reach ${r.pot}` : "At the peak"}</span></td>
                <td data-label="Job"><em className={`is-${r.status}`}>{STATUS[r.status]}</em></td>
              </tr>
            );
          })}</tbody>
        </table>
      ) : <p className="dk-none">Nobody fits that.</p>}
    </>
  );
}

export default function TrainingCamp({ franchiseState = {}, eventData = {}, onContinue, onBack }) {
  const next = eventData?.next_season || franchiseState?.next_season || {};
  const camp = useMemo(() => (next.training_camp && typeof next.training_camp === "object" ? next.training_camp : {}), [next]);
  const [view, setView] = useState("jobs");
  const [busy, setBusy] = useState(false);
  const opening = camp.opening_night || next.opening_night;
  const days = daysBetween(camp.camp_opens || next.preseason_start, opening);
  const short = Math.max(0, 20 - num(camp.nhl_count));
  const over = Math.max(0, num(camp.nhl_count) - (num(camp.roster_limit) || 23));
  const last = camp.last_season || {};
  const goal = camp.expectation;
  const space = num(camp.cap?.space);
  const start = async () => {
    setBusy(true);
    try { await onContinue?.(); } finally { setBusy(false); }
  };
  return createPortal(
    <div className="tc dk">
      <header className="tc-top">
        {onBack ? <button type="button" className="dk-btn" onClick={onBack}>Hub</button> : null}
        <TeamLogo team={{ abbr: camp.team_abbr, name: camp.team_name }} className="tc-logo" />
        <div><h1>Training camp</h1><p>{camp.team_name || "Your club"}, {camp.season_label || next.season_label}</p></div>
        <button type="button" className="dk-btn is-go is-big" disabled={busy || !onContinue} onClick={start}>{busy ? "Starting…" : "Start preseason"}</button>
      </header>
      <section className="tc-goal">
        <div className="tc-mission"><small>Your goal this year</small><h2>{goal?.title || "A fresh start"}</h2><p>{goal?.line || ""}</p></div>
        <dl className="tc-facts">
          <div><dt>Opening night</dt><dd>{days != null ? `${days} days` : shortDate(opening) || "Soon"}</dd><small>{camp.first_opponent ? `${camp.first_opponent}` : ""}</small></div>
          <div className={over || short ? "is-warn" : ""}><dt>NHL roster</dt><dd>{camp.nhl_count ?? "–"} players</dd><small>{over ? `Cut ${over} before opening night` : short ? `Sign or call up ${short} more` : "Ready to play"}</small></div>
          <div className={space < 0 ? "is-warn" : ""}><dt>Cap space</dt><dd>{cash(space)}</dd><small>{space < 0 ? "Over the cap" : "To spend"}</small></div>
          {last.pts != null ? <div><dt>Last season</dt><dd>{last.pts} points</dd><small>{last.w}-{last.l}-{last.otl}, {last.league_rank} of {last.teams}</small></div> : null}
        </dl>
      </section>
      <section className="tc-page">
        <div className="tc-views">
          <Tabs label="Training camp" value={view} onChange={setView} items={[["jobs", "Job battles"], ["report", "Player report"], ...(camp.preview && Object.keys(camp.preview).length ? [["preview", "Season preview"]] : [])]} />
        </div>
        {view === "jobs" ? <Jobs depth={camp.depth} players={list(camp.evaluations)} /> : null}
        {view === "report" ? <Report rows={list(camp.evaluations)} /> : null}
        {view === "preview" ? <SeasonPreview pre={camp.preview} outlook={camp.outlook || {}} /> : null}
      </section>
    </div>,
    document.body
  );
}
