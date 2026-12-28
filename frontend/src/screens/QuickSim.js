import React, { useEffect, useRef, useState } from "react";
import PlayerHeadshot from "../components/PlayerHeadshot";
import { getTeamLogoSrc } from "../utils/teamLogos";
import { liveAdvance, liveCommit, liveEvents, liveResume } from "../services/franchiseService";
import { Tabs } from "../components/kit";
import PixelArena from "../components/arena/PixelArena";
import { readGoals, scorerBoard } from "./quickSimGoals";
import "./QuickSim.css";

const speeds = [1, 2, 4, 8, 16];
const periodNames = ["All periods", "1st period", "2nd period", "3rd period", "Overtime", "Shootout"];
const filters = {
  "All plays": () => true,
  Goals: e => e.type === "goal" || (e.type === "shootout_attempt" && e.outcome === "GOAL"),
  "Shots on goal": e => e.type === "goal" || (e.type === "attempt" && e.outcome === "SAVED"),
  Attempts: e => ["goal", "attempt", "shootout_attempt"].includes(e.type),
  Penalties: e => e.type.startsWith("penalty"),
  Saves: e => e.outcome === "SAVED",
  Blocks: e => e.outcome === "BLOCKED",
  Misses: e => e.outcome === "MISSED",
  "Line changes": e => e.type === "line_change",
  Stoppages: e => e.type === "stoppage",
  Hits: e => e.type === "hit",
  Faceoffs: e => e.type === "faceoff",
};
const types = Object.keys(filters);
const STATS = [["goals", "Goals"], ["sog", "Shots on goal"], ["attempts", "Shot attempts"], ["hd_chances", "Dangerous chances"], ["xg", "Expected goals"],
  ["saves", "Saves"], ["hits", "Hits"], ["blocks", "Blocked shots"], ["fo_w", "Faceoffs won"], ["pp_goals", "Power play goals"], ["pim", "Penalty minutes"], ["giveaways", "Giveaways"], ["takeaways", "Takeaways"]];
const PAGE = 9;
const TICK = 330; // ms between updates; at 1× each one is two seconds of hockey, about six times real speed
const label = e => (e.type === "attempt" ? e.outcome || "Shot" : e.type).replaceAll("_", " ");
const finished = g => Boolean(g.final || g.status === "final" || g.status === "committed");

function ShotMap({ rows, selected, select }) {
  return <div className="qs-map" aria-label="Shot locations">
    <svg viewBox="0 0 200 85" aria-hidden="true">
      <rect x="0.6" y="0.6" width="198.8" height="83.8" rx="25" fill="#ffffff" />
      <path d="M75 1V84 M125 1V84 M100 1V84 M11 6V79 M189 6V79" />
      <circle cx="100" cy="42.5" r="15" />
      {[11,189].map(x => <g key={x}>
        <path d={x === 11 ? "M11 36a6.5 6.5 0 0 1 0 13Z" : "M189 36a6.5 6.5 0 0 0 0 13Z"} fill="#9ed2f2" />
        <rect x={x === 11 ? 8 : 189} y="39" width="3" height="7" fill="#c4271b" />
      </g>)}
      {[31,169].flatMap(x => [20.5,64.5].map(y => <g key={x+"-"+y}>
        <circle cx={x} cy={y} r="15" /><circle cx={x} cy={y} r="1" fill="#c4271b" />
      </g>))}
    </svg>
    {rows.filter(e => Number.isFinite(e.shot_loc?.x) && Number.isFinite(e.shot_loc?.y)).reverse().map(e =>
      <button key={e.seq} className={"qs-dot is-" + e.side + (e.type === "goal" ? " goal" : "")}
        aria-pressed={selected === e.seq} aria-label={e.clock + " " + e.description} title={e.description}
        style={{left: (50 + e.shot_loc.x / 2) + "%", top: (50 - e.shot_loc.y * 100 / 85) + "%"}}
        onClick={() => select(e.seq)}>{e.type === "goal" ? "G" : ""}</button>)}
  </div>;
}

export default function QuickSim({ initial, onWatch, onClose, onSaved }) {
  const [game, setGame] = useState(initial);
  const [events, setEvents] = useState([]);
  const [mode, setMode] = useState(initial.seq || initial.status === "paused" || finished(initial) ? "pause" : "play");
  const [speed, setSpeed] = useState(4);
  const [filter, setFilter] = useState(types[0]);
  const [period, setPeriod] = useState(0);
  const [selected, setSelected] = useState(null);
  const [offset, setOffset] = useState(0);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [ready, setReady] = useState(false);
  const [reload, setReload] = useState(0);
  const [tab, setTab] = useState("plays");
  const [flash, setFlash] = useState(null);
  const request = useRef(false);
  const tick = useRef(0);
  const misses = useRef(0);
  const session = initial.session_id;
  const final = finished(game);
  const clock = game.clock || {};
  const teams = game.teams || {};
  const paused = mode === "pause";
  const rows = events.filter(e => (!period || e.period === period) && filters[filter](e)).reverse();
  const start = Math.min(offset, Math.max(0, rows.length - 1));
  const focus = rows.find(e => e.seq === selected) || rows[start];
  const periodCount = Math.max(3, clock.period || 1, ...events.map(e => e.period || 0));

  useEffect(() => {
    let active = true;
    liveEvents(session, 0).then(data => {
      if (!active) return;
      setEvents(data.events || []);
      setGame(prev => ({ ...prev, ...data.snapshot_lite, seq: data.last_seq }));
      setReady(true);
    }).catch(() => { if (active) setError("Could not load the play log."); });
    return () => { active = false; };
  }, [session, reload]);

  useEffect(() => {
    if (!ready || paused || busy || final || error) return undefined;
    const timer = setTimeout(async () => {
      if (request.current) return;
      request.current = true;
      setBusy(true);
      tick.current = Date.now();
      try {
        if (game.status === "paused") await liveResume(session);
        const result = await liveAdvance(session, {
          quick_sim: true, since_seq: game.seq || 0, sim_to_end: mode === "end", sim_period: mode === "period",
          until_t: Number(clock.sec_elapsed_game || 0) + speed * 2,
        });
        misses.current = 0;
        const next = result.snapshot_lite;
        if (!next) throw new Error("Game state unavailable");
        setEvents(old => [...old, ...result.events.filter(e => e.seq > (old.at(-1)?.seq || 0))]);
        const scored = result.events.filter(e => e.type === "goal").at(-1);
        setFlash(scored && mode === "play" ? scored.seq : null);
        if (mode === "period") setOffset(0);
        setGame(prev => ({ ...prev, ...next, seq: result.last_seq }));
        if (next.clock?.intermission || finished(next)) setMode("pause");
      } catch (err) {
        // Something else is using the game for a moment: try the same step again instead of stopping.
        if (err.response?.status === 409 && err.response?.data?.detail?.busy && misses.current < 5) {
          misses.current += 1;
          setGame(prev => ({ ...prev }));
          return;
        }
        setMode("pause");
        setError(err.response?.data?.detail?.message || "Update interrupted. Reload the current game.");
      } finally {
        request.current = false;
        setBusy(false);
      }
    }, mode === "play" ? (flash ? Math.max(900, 2800 - speed * 220) : Math.max(0, TICK - (Date.now() - tick.current))) : 0);
    return () => clearTimeout(timer);
  }, [game, session, clock.sec_elapsed_game, ready, mode, speed, paused, busy, final, error, flash]);

  function play(next) {
    if (final || !ready || error) return;
    if (next !== "pause") {
      setFlash(null);
      setOffset(0);
      setSelected(null);
    }
    setMode(next);
  }
  function changeFilter(kind, value) {
    if (kind === "type") setFilter(value);
    else setPeriod(value);
    setOffset(0);
    setSelected(null);
  }
  function select(seq) {
    play("pause");
    setSelected(seq);
    setOffset(Math.max(0, Math.floor(rows.findIndex(e => e.seq === seq) / PAGE) * PAGE));
  }
  function page(delta) {
    play("pause");
    setSelected(null);
    setOffset(Math.max(0, Math.min(start + delta, Math.floor(Math.max(0, rows.length - 1) / PAGE) * PAGE)));
  }
  function cycleSpeed() {
    setSpeed(speeds[(speeds.indexOf(speed) + 1) % speeds.length]);
  }
  async function save() {
    if (request.current || !final) return;
    request.current = true;
    setBusy(true);
    try {
      await liveCommit(session);
      await onSaved();
    } catch (err) {
      if (err.response?.status === 404) {
        await onSaved("Game session closed. Check the calendar for the result.");
        return;
      }
      setError(err.response?.data?.detail?.message || "Could not confirm the saved result. Try saving again.");
    } finally {
      request.current = false;
      setBusy(false);
    }
  }

  const controls = useRef({});
  controls.current = {
    Space: () => play(paused ? "play" : "pause"), KeyS: cycleSpeed,
    KeyP: () => final ? save() : play("period"), KeyF: () => play("end"),
    ArrowLeft: () => page(-PAGE), ArrowRight: () => page(PAGE),
    KeyL: () => changeFilter("type", types[(types.indexOf(filter)+1)%types.length]),
    KeyR: () => changeFilter("period", (period+1)%(periodCount+1)),
    KeyM: () => setTab(v => (v === "stats" ? "plays" : "stats")),
  };
  useEffect(() => {
    function key(e) {
      if (e.repeat || e.ctrlKey || e.altKey || e.metaKey || e.target.tagName === "SELECT") return;
      if (e.code === "Space" && e.target.tagName === "BUTTON") return;
      if (controls.current[e.code]) {
        e.preventDefault();
        e.stopPropagation();
        controls.current[e.code]();
      }
    }
    const bindings = {0:"KeyP",2:"Space",3:"KeyS",6:"KeyL",7:"KeyR",9:"KeyM",14:"ArrowLeft",15:"ArrowRight"};
    let previous = [];
    const timer = setInterval(() => {
      if (document.hidden || !navigator.getGamepads) return;
      const pad = Array.from(navigator.getGamepads()).find(p => p?.mapping === "standard");
      const pressed = pad?.buttons.map(b => b.pressed) || [];
      pressed.forEach((down,i) => {
        if (down && !previous[i]) controls.current[bindings[i]]?.();
      });
      previous = pressed;
    }, 80);
    window.addEventListener("keydown", key, true);
    return () => { clearInterval(timer); window.removeEventListener("keydown", key, true); };
  }, []);

  const goals = readGoals(events, teams, final);
  const latest = goals.at(-1);
  const hot = !final && flash != null && latest?.seq === flash;
  const board = { away: scorerBoard(goals, game.roster, "away", initial.seq), home: scorerBoard(goals, game.roster, "home", initial.seq) };
  const arena = side => ({ primary: teams[side]?.colors?.[0], secondary: teams[side]?.colors?.[1] });
  const winner = !final || game.score?.home === game.score?.away ? "" : game.score.home > game.score.away ? "home" : "away";
  const decider = goals.find(g => g.tags[0] === "Game winner");

  function team(side) {
    const t = teams[side] || {};
    const logo = getTeamLogoSrc(t) || getTeamLogoSrc(t.abbr);
    return <div className={"qs-team is-" + side + ((hot && latest.side === side) || winner === side ? " is-hot" : "")}>
      {logo && <img src={logo} alt="" />}
      <div><b>{t.abbr || t.name}</b><small>{game.stats?.[side]?.sog ?? game.shots?.[side] ?? 0} shots</small></div>
      <strong>{game.score?.[side] ?? 0}</strong>
    </div>;
  }
  const face = e => {
    const id = e.shooter_id || e.meta?.player_id || e.meta?.hitter_id;
    return { ...game.roster?.[id], ...e.meta?.scorer_headshot, player_id: id, name: e.shooter_name || e.meta?.player_name || game.roster?.[id]?.name };
  };
  const status = final ? "Final" + (game.final?.decision && game.final.decision !== "REG" ? " / " + game.final.decision : "")
    : !ready ? "Loading" : paused ? (clock.intermission ? "Intermission" : "Paused")
    : mode === "period" ? "To period end" : mode === "end" ? "To final" : "Playing";
  const wait = !ready || !!error;
  function scorers(side) {
    return <section className={"qs-side is-" + side} aria-label={(teams[side]?.abbr || side) + " goal scorers"}>
      <h2>{teams[side]?.abbr || side}<small>Goals tonight</small></h2>
      {board[side].length ? <ol>{board[side].map(p => <li key={p.id} className={p.tonight ? "has-goal" : ""}>
        <PlayerHeadshot player={{ ...game.roster?.[p.id], player_id: p.id }} number={p.number} size="sm" showFlag={false}/>
        <div><p>{p.name}</p><small>{[p.number != null && "#" + p.number, p.pos, p.season + (p.season === 1 ? " goal" : " goals") + " this season"].filter(Boolean).join(" · ")}</small></div>
        <b aria-label={p.tonight + " tonight"}>{p.tonight}</b>
      </li>)}</ol> : <p className="dk-none">{ready ? "No scorers yet." : "Loading the lineups…"}</p>}
    </section>;
  }

  return <main className="qs dk" aria-label="Quick Sim">
    <div className="qs-stage"><PixelArena home={arena("home")} away={arena("away")} cheer={hot && latest.side === "home"}/></div>
    <header className="qs-top"><h1>Quick Sim</h1>
      {!final && <button className="dk-btn" disabled={busy} onClick={onWatch}>Watch on ice</button>}
      <button className="dk-btn" disabled={busy} onClick={onClose}>Back to calendar</button>
    </header>

    <section className="qs-score">
      {team("away")}
      <div className="qs-clock"><b>{final ? "Final" : clock.period === 5 ? "SO" : clock.display || "20:00"}</b>
        {!final && <span>{periodNames[clock.period || 1]}</span>}
        {status !== "Final" && <em>{status}</em>}
        {!final && game.manpower?.pp_side && <i>{teams[game.manpower.pp_side]?.abbr} power play, {Math.ceil(game.manpower.pp_sec_left || 0)}s</i>}</div>
      {team("home")}
    </section>

    <div className="qs-go">
      {final ? <button className="dk-btn is-go is-big" onClick={save} disabled={busy}>{busy ? "Saving…" : "Save result & return"}</button> :
        <><button className="dk-btn is-go is-big" onClick={controls.current.Space} disabled={wait}>{paused ? clock.intermission ? "Next period" : "Play" : "Pause"}</button>
          <div className="qs-speeds" role="group" aria-label="Speed"><span>Speed</span>
            {speeds.map(v => <button type="button" key={v} aria-label={`Speed ${v}×`} aria-pressed={speed === v} onClick={() => setSpeed(v)}>{v}×</button>)}</div>
          <button className="dk-btn" onClick={controls.current.KeyP} disabled={wait}>Sim period</button>
          <button className="dk-btn" onClick={controls.current.KeyF} disabled={wait}>Sim to end</button></>}
    </div>

    {error && <div className="qs-error" role="alert">{error} {!final && <button className="dk-btn" onClick={() => {
      setMode("pause"); setError(""); setReady(false); setReload(n => n+1);
    }}>Reload game</button>}</div>}

    {hot && <section className={"qs-goal is-" + latest.side} key={latest.seq} role="status">
      <strong>Goal!</strong>
      <PlayerHeadshot player={face(latest)} size="lg" showFlag={false}/>
      <div><h2>{latest.shooter_name || teams[latest.side]?.abbr}</h2><p>{latest.meaning}</p>
        <small>{latest.assist_names?.length ? "From " + latest.assist_names.join(" and ") : "Unassisted"}</small></div>
    </section>}

    {winner && <section className="qs-result"><h2>{teams[winner]?.abbr} win {Math.max(game.score.home, game.score.away)}-{Math.min(game.score.home, game.score.away)}</h2>
      {decider?.shooter_name && <p>{decider.shooter_name} scored the winner.</p>}</section>}

    <div className="qs-body">
      {scorers("away")}
      <section className="qs-more">
        <Tabs label="Game detail" value={tab} onChange={setTab} items={[["plays", "Play by play"], ["goals", `Goals (${goals.length})`], ["shots", "Shot map"], ["stats", "Team stats"]]}/>
        {["plays", "shots"].includes(tab) && <div className="qs-filters">
          <select aria-label="Play type" value={filter} onChange={e => changeFilter("type",e.target.value)}>
            {types.map(t => <option key={t}>{t}</option>)}
          </select>
          <select aria-label="Period" value={period} onChange={e => changeFilter("period",Number(e.target.value))}>
            {periodNames.slice(0,periodCount+1).map((p,i) => <option key={p} value={i}>{p}</option>)}
          </select>
        </div>}
        {tab === "plays" && <>
          {rows.slice(start,start+PAGE).map(e =>
            <button key={e.seq} className={"qs-row is-" + e.side + (e.type === "goal" ? " is-goal" : e.type === "penalty" ? " is-penalty" : "")} aria-pressed={focus?.seq === e.seq} onClick={() => select(e.seq)}>
              <small>{e.type === "final" ? "" : <>{e.clock}<br/>{["", "1st", "2nd", "3rd", "OT", "SO"][e.period] || ""}</>}</small>
              <b>{e.team_abbr}</b>
              <span>{e.type === "goal" && e.shooter_name
                ? ["Goal:", e.shooter_name, e.empty_net ? "into an empty net" : e.goalie_name && "on " + e.goalie_name].filter(Boolean).join(" ")
                : e.description || e.shooter_name || label(e)}</span>
            </button>)}
          {!rows.length && <p className="dk-none">{ready ? "No matching plays yet." : "Loading the plays…"}</p>}
          {rows.length > PAGE && <nav><button className="dk-btn" disabled={!start} onClick={() => page(-PAGE)}>Newer</button>
            <span>{start+1} to {Math.min(rows.length,start+PAGE)} of {rows.length}</span>
            <button className="dk-btn" disabled={start+PAGE >= rows.length} onClick={() => page(PAGE)}>Older</button></nav>}
        </>}
        {tab === "goals" && <div className="qs-goals" aria-label="Goals">
          {goals.length ? <ol>{[...goals].reverse().map(e => <li key={e.seq} className={"is-" + e.side + (e.big ? " is-big" : "")}>
          <PlayerHeadshot player={face(e)} size="md" showFlag={false}/>
          <div><h3>{e.meaning}</h3>
            <p>{e.shooter_name || teams[e.side]?.abbr}{e.night > 1 ? `, ${e.night === 3 ? "hat trick" : `${e.night} tonight`}` : ""}</p>
            <small>{e.assist_names?.length ? "Assists: " + e.assist_names.join(", ") : "Unassisted"}</small>
            {e.meta?.legacy && <small>{e.meta.legacy}</small>}
          </div>
          <span><b>{e.after.away}-{e.after.home}</b><small>{e.clock}, {["", "1st", "2nd", "3rd", "OT", "SO"][e.period] || ""}</small>
            {e.tags.map(t => <i key={t}>{t}</i>)}</span>
        </li>)}</ol> : <p className="dk-none">{ready ? "No goals yet." : "Loading the game…"}</p>}</div>}
        {tab === "shots" && <><div className="qs-legend"><b className="is-away">{teams.away?.abbr}</b><span>G marks a goal. Tap a shot to see who took it.</span><b className="is-home">{teams.home?.abbr}</b></div>
          <ShotMap rows={rows} selected={focus?.seq} select={select}/>
          <p>{focus?.shooter_name ? [focus.shooter_name, focus.goalie_name && "on " + focus.goalie_name, focus.clock].filter(Boolean).join(", ") : focus?.description}</p></>}
        {tab === "stats" && <table className="qs-stats"><thead><tr><th>{teams.away?.abbr}</th><th>Team stats</th><th>{teams.home?.abbr}</th></tr></thead>
          <tbody>{STATS.filter(([k]) => typeof game.stats?.away?.[k] === "number").map(([k, name]) => {
            const [a, h] = [game.stats.away[k], game.stats.home?.[k] ?? 0];
            const show = v => (k === "xg" ? v.toFixed(1) : v);
            return <tr key={k}><td className={a > h ? "is-best" : ""}>{show(a)}</td><th>{name}</th><td className={h > a ? "is-best" : ""}>{show(h)}</td></tr>;
          })}</tbody></table>}
      </section>
      {scorers("home")}
    </div>
  </main>;
}
