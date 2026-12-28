/**
 * Film room: the shelf of season films and the full-screen player.
 * A film is a list of scenes built from the save by services/season_film.py; this file only draws them.
 */
import React, { useCallback, useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { api } from "../../services/api";
import { liveTtsUrl } from "../../services/franchiseService";
import { getTeamLogoSrc, toLogoUrl } from "../../utils/teamLogos";
import PlayerHeadshot from "../PlayerHeadshot";
import { apiError } from "./legacyApi";

const load = (url) => api.get(url, { timeout: 20000 }).then((r) => r.data);
const crest = (abbr) => toLogoUrl(getTeamLogoSrc({ abbreviation: abbr, abbr }));
/** Records and scores stay in one piece at the end of a line. */
const glue = (t) => String(t || "").replace(/(\d)-(?=\d)/g, "$1\u2011");
const wait = (s) => 4200 + String(s.text || "").length * 52;

function Crest({ abbr, size = 64 }) {
  const src = crest(abbr);
  return src ? <img className="film-crest" src={src} alt="" width={size} height={size} /> : <b className="film-crest is-text">{abbr}</b>;
}

/** Wins minus losses, night by night. The line draws itself. */
function Curve({ scene }) {
  const pts = scene.curve;
  const lo = Math.min(0, ...pts);
  const hi = Math.max(0, ...pts);
  const W = 1000;
  const H = 260;
  const x = (i) => 10 + (i / Math.max(1, pts.length - 1)) * (W - 20);
  const y = (v) => 14 + ((hi - v) / Math.max(1, hi - lo)) * (H - 28);
  const d = pts.map((v, i) => `${i ? "L" : "M"}${x(i).toFixed(1)} ${y(v).toFixed(1)}`).join(" ");
  const marks = scene.marks || (scene.at != null ? [{ i: scene.at, label: "Here", good: scene.good }] : []);
  return (
    <figure className="film-curve">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Wins minus losses through the season" preserveAspectRatio="none">
        <line x1="0" x2={W} y1={y(0)} y2={y(0)} className="film-curve__zero" />
        {scene.at != null ? <line x1={x(scene.at)} x2={x(scene.at)} y1="0" y2={H} className="film-curve__cut" /> : null}
        <path d={d} pathLength="1" className="film-curve__line" />
      </svg>
      {marks.map((m) => (
        <span key={m.label} className={`film-mark ${m.good ? "is-good" : "is-bad"} ${x(m.i) > 720 ? "is-left" : ""}`} style={{ left: `${x(m.i) / 10}%`, top: `${(y(pts[m.i]) / H) * 100}%` }}><i />{m.label}</span>
      ))}
      <figcaption>Wins minus losses, game 1 to game {pts.length}</figcaption>
    </figure>
  );
}

function Score({ s, good }) {
  return (
    <div className={`film-score ${good ? "is-good" : "is-bad"}`}>
      <Crest abbr={s.us} size={92} />
      <strong>{s.a}<i>–</i>{s.b}</strong>
      <Crest abbr={s.them} size={92} />
      {s.periods?.[0]?.length ? (
        <table>
          <thead><tr><th aria-label="Club" /><th>1</th><th>2</th><th>3</th><th>Final</th></tr></thead>
          <tbody>
            <tr><th>{s.us}</th>{s.periods[0].map((v, i) => <td key={i}>{v}</td>)}<td>{s.a}</td></tr>
            <tr><th>{s.them}</th>{s.periods[1].map((v, i) => <td key={i}>{v}</td>)}<td>{s.b}</td></tr>
          </tbody>
        </table>
      ) : null}
    </div>
  );
}

function Scene({ film, scene }) {
  return (
    <div className={`film-scene is-${scene.kind}`}>
      <p className="film-kicker">{scene.kicker}</p>
      <h2>{scene.head}</h2>
      {scene.sub ? <p className="film-sub">{scene.sub}</p> : null}
      {scene.kind === "open" ? <Crest abbr={film.abbr} size={150} /> : null}
      {scene.kind === "rival" ? <Crest abbr={scene.opp} size={120} /> : null}
      {scene.curve ? <Curve scene={scene} /> : null}
      {scene.score ? <Score s={scene.score} good={scene.good} /> : null}
      {scene.people?.length ? (
        <div className="film-people">
          {scene.people.map((p) => (
            <figure key={p.id}>
              <PlayerHeadshot player={{ ...p.face, player_id: p.id, id: p.id, name: p.name, position: p.pos }} size="xl" showFlag={false} />
              {p.name !== scene.head ? <figcaption>{p.name}</figcaption> : null}
            </figure>
          ))}
        </div>
      ) : null}
      {scene.stats?.length ? <div className="film-stats">{scene.stats.map((x, i) => <span key={`${x.l}${i}`}><b>{x.v}</b><small>{x.l}</small></span>)}</div> : null}
      {scene.series?.length ? (
        <div className="film-series">
          {scene.series.map((x) => (
            <div key={x.round} className={x.won > x.lost ? "is-good" : "is-bad"}>
              <Crest abbr={x.abbr} size={54} />
              <strong>{x.won}–{x.lost}</strong>
              <span>{x.games.map((g, i) => <i key={i} className={g.w ? "is-w" : "is-l"}>{g.s}{g.ot ? " OT" : ""}</i>)}</span>
            </div>
          ))}
        </div>
      ) : null}
      <p className="film-text">{glue(scene.text)}</p>
      {scene.awards?.length ? <ul className="film-awards">{scene.awards.map((a) => <li key={a.award}><b>{a.award}</b>{a.who ? <span>{a.who}</span> : null}</li>)}</ul> : null}
      {scene.cast?.length ? <ul className="film-cast">{scene.cast.map((c) => <li key={c.name}><span>{c.name}</span><b>{c.line}</b></li>)}</ul> : null}
    </div>
  );
}

function Player({ film, onClose }) {
  const [i, setI] = useState(0);
  const [on, setOn] = useState(true);
  const [voice, setVoice] = useState(() => { try { return localStorage.getItem("film-voice") !== "off"; } catch { return true; } });
  const [keys, setKeys] = useState(null);
  const [left, setLeft] = useState(false);
  const root = useRef(null);
  const audio = useRef(null);
  const n = film.scenes.length;
  const scene = film.scenes[i];
  const go = useCallback((d) => { setLeft(false); setI((v) => Math.max(0, Math.min(n - 1, v + d))); }, [n]);

  useEffect(() => { api.post(`/api/franchise/films/${film.season}/voice`, {}, { timeout: 15000 }).then((r) => setKeys(r.data.keys)).catch(() => setKeys([])); }, [film.season]);
  useEffect(() => {
    const was = document.activeElement;
    root.current?.focus();
    return () => was?.focus?.();
  }, []);
  useEffect(() => {
    const key = (e) => {
      if (e.key === "Escape") onClose();
      else if (e.key === "ArrowRight") go(1);
      else if (e.key === "ArrowLeft") go(-1);
      else if (e.key === " " && e.target.tagName !== "BUTTON") setOn((v) => !v);
      else return;
      e.preventDefault();
      e.stopPropagation();
    };
    window.addEventListener("keydown", key, true);
    return () => window.removeEventListener("keydown", key, true);
  }, [go, onClose]);

  /* The narrator. A clip that is not ready yet is asked for again a few times, then the scene plays silent. */
  const clip = voice ? keys?.[i] : null;
  const [talking, setTalking] = useState(false);
  useEffect(() => {
    if (!clip) return undefined;
    let dead = false;
    let tries = 0;
    let t;
    const a = new Audio();
    audio.current = a;
    a.onended = () => { if (!dead) { setTalking(false); setLeft(true); } };
    a.onerror = () => { tries += 1; if (!dead && tries < 8) t = setTimeout(play, 900); };
    const play = () => { a.src = liveTtsUrl(clip); a.play().then(() => !dead && setTalking(true)).catch(() => {}); };
    play();
    return () => { dead = true; clearTimeout(t); a.pause(); a.src = ""; audio.current = null; setTalking(false); };
  }, [clip]);
  useEffect(() => {
    const a = audio.current;
    if (!a || !a.src) return;
    if (on) a.play().catch(() => {}); else a.pause();
  }, [on]);

  useEffect(() => {
    if (!on || i === n - 1 || talking) return undefined;
    const t = setTimeout(() => go(1), left ? 1300 : wait(scene));
    return () => clearTimeout(t);
  }, [on, i, n, talking, left, scene, go]);

  return createPortal(
    <div className={`film ${on ? "" : "is-paused"} ${film.won_cup ? "is-cup" : ""}`} role="dialog" aria-modal="true" aria-label={`Season film: ${film.title}`} tabIndex={-1} ref={root}>
      <header>
        <div className="film-ticks" aria-hidden>{film.scenes.map((s, k) => <i key={k} className={k < i ? "is-done" : k === i ? "is-now" : ""} style={{ "--film-t": `${wait(s)}ms` }} />)}</div>
        <b>{film.club}, {film.label}</b>
        <button type="button" aria-pressed={voice} onClick={() => setVoice((v) => { try { localStorage.setItem("film-voice", v ? "off" : "on"); } catch { /* storage off */ } return !v; })}>{voice ? "Voice on" : "Voice off"}</button>
        <button type="button" onClick={onClose}>Close</button>
      </header>
      <main key={i} aria-live="polite"><Scene film={film} scene={scene} /></main>
      <footer>
        <button type="button" disabled={i === 0} onClick={() => go(-1)}>Back</button>
        <button type="button" onClick={() => setOn((v) => !v)}>{on ? "Pause" : "Play"}</button>
        <span>{i + 1} of {n}</span>
        {i === n - 1 ? <button type="button" className="is-go" onClick={() => { setLeft(false); setI(0); }}>Watch again</button> : <button type="button" className="is-go" onClick={() => go(1)}>Next</button>}
      </footer>
    </div>,
    document.body
  );
}

export default function FilmRoom() {
  const [rows, setRows] = useState(null);
  const [err, setErr] = useState("");
  const [film, setFilm] = useState(null);
  const open = useCallback((season) => load(`/api/franchise/films/${season}`).then(setFilm).catch((e) => setErr(apiError(e))), []);
  useEffect(() => {
    let alive = true;
    load("/api/franchise/films").then((d) => {
      if (!alive) return;                                        // a page that already closed must not use up the request
      setRows(d.films);
      let want = "";
      try { want = sessionStorage.getItem("film-open") || ""; sessionStorage.removeItem("film-open"); } catch { /* storage off */ }
      if (want && d.films[0]) open(want === "latest" ? d.films[0].season : want);
    }).catch((e) => { if (alive) { setRows([]); setErr(apiError(e)); } });
    return () => { alive = false; };
  }, [open]);
  if (!rows) return <div className="lgh-empty is-loading">Finding the reels…</div>;
  const [first, ...rest] = rows;
  return (
    <div className="film-room">
      {err ? <div className="lgh-empty is-err">{err}</div> : null}
      {!first && !err ? <div className="lgh-empty">Your first film is made when a season ends. It tells the story of your year: the best night, the worst one, the turn, the trade and the spring.</div> : null}
      {first ? (
        <button type="button" className={`film-poster is-big ${first.won_cup ? "is-cup" : ""}`} onClick={() => open(first.season)}>
          <Crest abbr={first.abbr} size={170} />
          <span><small>{first.label}</small><strong>{first.title}</strong><em>{first.sub}</em><b>{first.record}, {first.pts} points. {first.result}.</b><i>Watch the film</i></span>
        </button>
      ) : null}
      {rest.length ? <div className="film-shelf">{rest.map((f) => (
        <button type="button" key={f.season} className={`film-poster ${f.won_cup ? "is-cup" : ""}`} onClick={() => open(f.season)}>
          <Crest abbr={f.abbr} size={76} />
          <span><small>{f.label}</small><strong>{f.title}</strong><b>{f.record}. {f.result}.</b></span>
        </button>
      ))}</div> : null}
      {film ? <Player film={film} onClose={() => setFilm(null)} /> : null}
    </div>
  );
}
