import React, { useState } from "react";
import { TeamLogoMark } from "../../screens/statsCentral/cells";

/* GM Office, "Rookie tournament": three games with your kids before camp opens (backend: services/rookie_tournament.py). */

const Logo = ({ t }) => <TeamLogoMark team={{ team_id: t.id, id: t.id, abbreviation: t.abbr, abbr: t.abbr, name: t.name }} size="table" />;
const clock = (at) => `${["1st", "2nd", "3rd"][Math.floor(at / 1200)]} period, ${Math.floor((at % 1200) / 60)}:${String(at % 60).padStart(2, "0")}`;
const many = (n, w) => `${n} ${w}${n === 1 ? "" : "s"}`;
const NTH = ["first", "second", "third", "last"];

function Game({ g, clubs, fresh }) {
  const home = clubs[g.home]; const away = clubs[g.away];
  return (
    <article className={`rkt-game${fresh ? " is-fresh" : ""}`}>
      <header>
        <span><Logo t={away} /><b>{away.name}</b><strong>{g.score[1]}</strong></span>
        <span><Logo t={home} /><b>{home.name}</b><strong>{g.score[0]}</strong></span>
      </header>
      {g.so ? <p>{clubs[g.so].name} win the shootout.</p> : null}
      {g.mine ? <p className="rkt-job"><b>{g.job} had the big job.</b> {g.got >= 2 ? `${many(g.got, "point")}. He got better tonight.` : g.got === 1 ? "One point. A small step forward." : "No points. He takes it hard."}</p> : null}
      {g.mine ? <ol>{g.goals.map((x, i) => (
        <li key={i} style={fresh ? { animationDelay: `${0.35 * i}s` } : undefined}><Logo t={clubs[x.team]} /><span><b>{x.by}</b>{x.aid.length ? ` from ${x.aid.join(" and ")}` : ", on his own"}</span><small>{clock(x.at)}</small></li>))}
        {g.goals.length ? null : <li>No goals in the whole game.</li>}</ol> : null}
    </article>);
}

export default function RookiesDesk({ data, act, reload, Face }) {
  const d = data.rookies;
  const [job, setJob] = useState("");
  const [net, setNet] = useState("");
  const [fresh, setFresh] = useState(-1);
  if (d.stage === "none") return <div className="agt rkt"><section className="agt-one"><h2>Next September</h2><p>Four clubs bring their kids together before camp opens. You choose who gets the big job.</p></section></div>;
  const send = async (body) => { const r = await act({ action: "rookies", ...body }); if (r?.ok) { setFresh(r.game ?? -1); setJob(""); reload(); } };
  const skaters = d.men.filter((m) => m.pos !== "G" && !m.guest).sort((a, b) => b.ovr - a.ovr);
  const goalies = d.men.filter((m) => m.pos === "G" && !m.guest);
  const pick = skaters.find((m) => m.id === job);
  const mineNow = goalies.find((m) => m.id === net) || goalies[0];
  const place = d.table.findIndex((r) => d.clubs[r.id].mine);
  const mineGames = d.games.map((g, i) => ({ ...g, i }));
  const latest = fresh >= 0 ? mineGames.find((g) => g.i === fresh && g.mine) || mineGames.filter((g) => g.mine).pop() : null;
  return (
    <div className="agt rkt">
      <section className={`agt-one rkt-top${d.stage === "done" && place === 0 ? " is-won" : ""}`}>
        <div>
          <h2>{d.stage === "done" ? (place === 0 ? "Your kids won it" : `Your kids came ${NTH[place]}`) : `Game ${d.round + 1} of 3`}</h2>
          <p>{d.stage === "done" ? `${d.past[0]?.mvp} (${d.past[0]?.mvp_abbr}) was the best player.` : "Four clubs, three games each. Only men of 22 and under who are not NHL regulars yet."}</p>
        </div>
        {d.foe ? <div className="rkt-foe"><Logo t={d.foe} /><span>Next opponent<b>{d.foe.name}</b></span></div> : null}
      </section>
      {latest ? <section className="agt-one"><h2>How it went</h2><Game g={latest} clubs={d.clubs} fresh /></section> : null}
      {d.stage !== "done" ? (
        <section className="agt-one">
          <h2>Who gets the big job?</h2>
          <p>He plays first line and first power play. Two points make him better for good. No points hurt his confidence.</p>
          <div className="rkt-men">{skaters.slice(0, 12).map((m) => (
            <button type="button" key={m.id} aria-pressed={job === m.id} className={job === m.id ? "is-on" : ""} onClick={() => setJob(m.id)}>
              <Face p={{ ...m.face, id: m.id, name: m.name, pos: m.pos, age: m.age }} /><span><b>{m.name}</b>{m.pos}, {m.age}{m.gp ? `. ${many(m.g, "goal")}, ${many(m.a, "assist")}` : ""}</span><strong>{m.ovr}</strong>
            </button>))}</div>
          <div className="rkt-go">
            {goalies.length > 1 ? <div className="rkt-net"><b>In goal</b>{goalies.map((m) => (
              <button type="button" key={m.id} aria-pressed={mineNow?.id === m.id} className={mineNow?.id === m.id ? "is-on" : ""} onClick={() => setNet(m.id)}>{m.name} <b>{m.ovr}</b>{m.sv ? ` (${m.sv})` : ""}</button>))}</div> : null}
            <button type="button" className="gmo-btn gmo-btn--go" disabled={!pick} onClick={() => send({ do: "play", job, goalie: mineNow?.id })}>{pick ? `Play game ${d.round + 1}` : "Pick your man first"}</button>
          </div>
        </section>) : null}
      {d.guests.length ? (
        <section className="agt-one">
          <h2>On try-out with you</h2>
          <p>Nobody drafted them, and nobody can tell you how good they are. {d.stage === "done" ? "Two points or more, and you may offer a contract." : "Watch what they do."}</p>
          <div className="rkt-guests">{d.guests.map((m) => (
            <article key={m.id}><Face p={{ ...m.face, id: m.id, name: m.name, pos: m.pos, age: m.age }} /><span><b>{m.name}</b>{m.pos}, {m.age}. {m.gp ? `${many(m.g, "goal")}, ${many(m.a, "assist")} in ${many(m.gp, "game")}` : "First game still to come"}</span>
              {m.signed ? <strong>{m.ovr} overall. Yours.</strong> : d.can_sign && m.want ? <button type="button" className="gmo-btn gmo-btn--go" onClick={() => send({ do: "sign", player_id: m.id })}>Sign him</button> : d.stage === "done" ? <em>Back to school</em> : null}</article>))}</div>
        </section>) : null}
      <div className="rkt-two">
        <section className="agt-one"><h2>Table</h2>
          <table><thead><tr><th>Club</th><th>Won</th><th>Lost</th><th>Goals</th><th>Points</th></tr></thead><tbody>{d.table.map((r) => (
            <tr key={r.id} className={d.clubs[r.id].mine ? "is-mine" : ""}><td><Logo t={d.clubs[r.id]} /> {d.clubs[r.id].abbr}</td><td>{r.w}</td><td>{r.l + r.sol}</td><td>{r.gf}-{r.ga}</td><td><b>{r.pts}</b></td></tr>))}</tbody></table>
        </section>
        <section className="agt-one"><h2>Best players</h2>
          {d.leaders.length ? <table><thead><tr><th>Player</th><th>Goals</th><th>Assists</th><th>Points</th></tr></thead><tbody>{d.leaders.map((m) => (
            <tr key={m.id} className={m.mine ? "is-mine" : ""}><td>{m.name} <small>{m.abbr}</small></td><td>{m.g}</td><td>{m.a}</td><td><b>{m.pts}</b></td></tr>))}</tbody></table> : <p>Nobody has played yet.</p>}
        </section>
      </div>
      {d.games.length ? <section className="agt-one"><h2>All games</h2><div className="rkt-all">{mineGames.map((g) => <Game key={g.i} g={{ ...g, goals: [], mine: false }} clubs={d.clubs} />)}</div></section> : null}
      {d.past.length > 1 ? <section className="agt-one"><h2>Other years</h2><ul className="rkt-past">{d.past.slice(1).map((p) => <li key={p.season}><b>{p.season}</b>{p.won} won it, you came {NTH[p.place - 1]}. Best player: {p.mvp} ({p.mvp_abbr}).</li>)}</ul></section> : null}
    </div>
  );
}
