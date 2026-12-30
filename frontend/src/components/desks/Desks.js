import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { api } from "../../services/api";
import { useGameUI } from "../../game/GameUIContext";
import { SCREENS } from "../../game/constants";
import PlayerHeadshot from "../PlayerHeadshot";
import { TeamLogo, money } from "../kit";
import "./Desks.css";

/* Everyday GM jobs that open from the screen they belong to. Rules and state: backend/services/gm_desks.py. */

const nth = (n) => `${n}${[11, 12, 13].includes(n % 100) ? "th" : ["th", "st", "nd", "rd"][n % 10] || "th"}`;
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
const Face = ({ p }) => <span className="dsk-face"><PlayerHeadshot player={{ ...(p.face || {}), id: p.id, name: p.name, position: p.pos }} size="sm" showFlag={false} number="" preferPhoto /></span>;
const Man = ({ p, children }) => <div className="dsk-man"><Face p={p} /><div><strong>{p.name}</strong><small>{children}</small></div></div>;
const None = ({ children }) => <p className="dsk-none">{children}</p>;

/* ---------------------------------------------------------------- Calendar */
const PLACE = {
  attack: (f) => `${nth(f.place)} most in the league`,
  defence: (f) => `${nth(f.place)} best of ${f.of}`,
  pk: (f) => `${nth(f.place)} best of ${f.of}`,
  goalie: (f) => f.who,
  star: (f) => `${f.who}. ${f.note}`,
};
function Plan({ d, act, busy }) {
  const [at, setAt] = useState(0);
  const g = d.games[Math.min(at, d.games.length - 1)];
  if (!g) return <None>No games left to plan for.</None>;
  return (
    <>
      <nav className="dsk-days" aria-label="Your next games">
        {d.games.map((x, i) => <button key={x.day} type="button" aria-pressed={x === g} className={x === g ? "is-on" : ""} onClick={() => setAt(i)}><TeamLogo team={x.abbr} /><span>{x.home ? "vs" : "at"} {x.foe}<small>{x.date}</small></span>{x.pick ? <b>Plan set</b> : null}</button>)}
      </nav>
      <div className="dsk-two">
        <section>
          <h3>What you know about the {g.foe}</h3>
          {g.ready ? (
            <ul className="dsk-facts">
              {g.facts.map((f) => <li key={f.k}><span>{f.label}<small>{PLACE[f.k](f)}</small></span><b>{f.value}</b></li>)}
            </ul>
          ) : <None>Too early. They need five games on tape.</None>}
        </section>
        <section>
          <h3>How will you play them?</h3>
          <div className="dsk-picks">
            {d.plans.map((p) => (
              <button key={p.key} type="button" disabled={busy || !g.ready} aria-pressed={g.pick === p.key} className={g.pick === p.key ? "is-on" : ""} onClick={() => act({ day: g.day, plan: g.pick === p.key ? "" : p.key })}>
                <strong>{p.name}</strong><span>{p.text}</span><small>{p.beats}</small>
              </button>
            ))}
          </div>
          <p className="dsk-note">The right read makes a win about 2 in 100 more likely. The wrong one costs you half that. No plan changes nothing.</p>
        </section>
      </div>
      {d.log.length ? (
        <section>
          <h3>Your reads <small>{d.record.right} right, {d.record.wrong} wrong</small></h3>
          <ul className="dsk-log">{d.log.map((x) => <li key={x.date + x.foe} className={`is-${x.read}`}><b>{x.read === "right" ? "Right read" : x.read === "wrong" ? "Wrong read" : "No effect"}</b><span>{x.plan} against the {x.foe}{x.better ? `. ${x.better} was the one` : ""}</span><em>{x.score}</em></li>)}</ul>
        </section>
      ) : null}
    </>
  );
}

/* ---------------------------------------------------------------- Strategy Board */
function Nets({ d, act, busy }) {
  if (!d.games.length) return <None>No games left.</None>;
  return (
    <>
      <p className="dsk-lead">Pick a starter for any date. Leave the rest to the coach. A goalie who is hurt that day does not play.</p>
      <div className="dsk-scroll">
        <table className="dsk-net">
          <thead><tr><th>Game</th><th>Coach</th>{d.goalies.map((p) => <th key={p.id}><Man p={p}>{p.ovr} overall{p.sv ? `, ${p.sv}, ${plural(p.gp, "game")}` : ""}{p.hurt ? ", hurt" : ""}</Man></th>)}</tr></thead>
          <tbody>
            {d.games.map((g) => (
              <tr key={g.day}>
                <th scope="row"><TeamLogo team={g.abbr} /><span>{g.home ? "vs" : "at"} {g.foe}<small>{g.date}{g.rank ? `, ${nth(g.rank)} overall` : ""}</small></span>{g.b2b ? <b>Back to back</b> : null}</th>
                {["", ...d.goalies.map((p) => p.id)].map((id) => <td key={id}><button type="button" disabled={busy} aria-pressed={g.pick === id} aria-label={`${id ? d.goalies.find((p) => p.id === id).name : "Coach decides"}, ${g.date}`} className={g.pick === id ? "is-on" : ""} onClick={() => act({ day: g.day, player_id: id })}>{g.pick === id ? (id ? "Starts" : "Decides") : ""}</button></td>)}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}

/* ---------------------------------------------------------------- Roster Board */
function Stint({ d, act, busy }) {
  return (
    <>
      <p className="dsk-lead">A player who has missed time can play {d.games} games in the AHL. No waivers. He misses {d.games} of yours, then comes back {d.gain} overall better for {d.lasts} games.</p>
      {d.away.length ? <section><h3>Down there now</h3><ul className="dsk-rows">{d.away.map((p) => <li key={p.id}><Man p={p}>{p.pos}, {p.ovr} overall</Man><b>{plural(p.left, "game")} left</b></li>)}</ul></section> : null}
      <section>
        <h3>Who could use it</h3>
        {d.can.length ? <ul className="dsk-rows">{d.can.map((p) => <li key={p.id}><Man p={p}>{p.pos}, {p.ovr} overall. {p.why}</Man><button type="button" className="is-go" disabled={busy} onClick={() => act({ player_id: p.id })}>Send him</button></li>)}</ul> : <None>Nobody. It is for players back from a long injury, or who hardly play.</None>}
      </section>
      {d.done.length ? <section><h3>Back this season</h3><ul className="dsk-log">{d.done.map((x) => <li key={x.name}><b>{x.name}</b><span>{x.line}</span></li>)}</ul></section> : null}
    </>
  );
}

/* ---------------------------------------------------------------- Contracts */
export function planYears(d, moves, adds) {
  return d.years.map((label, y) => {
    let used = y ? 0 : d.gap; let men = 0;
    d.players.forEach((p) => {
      const m = moves[p.id] || {};
      if (m.out) return;
      if (y < p.years) { used += p.hit; men += 1; } else if (m.keep) { used += p.ask; men += 1; }
    });
    adds.forEach((a) => { if (y < a.years) { used += a.hit; men += 1; } });
    return { label, cap: d.caps[y], used, men, room: d.caps[y] - used, open: Math.max(0, 23 - men) };
  });
}
function Planner({ d }) {
  const [moves, setMoves] = useState({});
  const [adds, setAdds] = useState([]);
  const [who, setWho] = useState({ name: "", hit: "", years: "3" });
  const years = useMemo(() => planYears(d, moves, adds), [d, moves, adds]);
  const set = (id, k) => setMoves((m) => ({ ...m, [id]: { ...m[id], [k]: !m[id]?.[k] } }));
  const changed = adds.length || Object.values(moves).some((m) => m.out || m.keep);
  return (
    <>
      <p className="dsk-lead">Try things out. Nothing here is real until you do it. {d.known > 3 ? "" : d.known > 1 ? `The caps after ${d.years[d.known - 1]} are estimates.` : "Caps after this season are estimates."}</p>
      <div className="dsk-years">
        {years.map((y) => (
          <div key={y.label} className={y.room < 0 ? "is-over" : ""}>
            <h3>{y.label}</h3>
            <strong>{y.room < 0 ? `${money(-y.room)} over` : `${money(y.room)} free`}</strong>
            <i><u style={{ width: `${Math.min(100, (100 * y.used) / y.cap)}%` }} /></i>
            <span>{money(y.used, 1)} of {money(y.cap, 1)}</span>
            <span>{y.men} signed{y.open ? `, ${money(Math.max(0, y.room) / y.open)} for each open spot` : ""}</span>
          </div>
        ))}
      </div>
      <form className="dsk-add" onSubmit={(e) => { e.preventDefault(); const hit = Number(who.hit); if (!(hit > 0)) return; setAdds((a) => [...a, { id: `${Date.now()}`, name: who.name.trim() || "New player", hit, years: Number(who.years) }]); setWho({ name: "", hit: "", years: "3" }); }}>
        <h3>Add a player</h3>
        <input aria-label="Name" placeholder="Name" value={who.name} onChange={(e) => setWho({ ...who, name: e.target.value })} />
        <input aria-label="Cap hit in millions" placeholder="Cap hit, $M" inputMode="decimal" value={who.hit} onChange={(e) => setWho({ ...who, hit: e.target.value.replace(/[^\d.]/g, "") })} />
        <select aria-label="Years" value={who.years} onChange={(e) => setWho({ ...who, years: e.target.value })}>{[1, 2, 3, 4, 5, 6, 7, 8].map((n) => <option key={n} value={n}>{plural(n, "year")}</option>)}</select>
        <button type="submit" className="is-go">Add</button>
        {changed ? <button type="button" onClick={() => { setMoves({}); setAdds([]); }}>Start over</button> : null}
      </form>
      <div className="dsk-scroll">
        <table className="dsk-cap">
          <thead><tr><th>Player</th>{d.years.map((y) => <th key={y}>{y}</th>)}<th aria-label="Changes" /></tr></thead>
          <tbody>
            {adds.map((a) => <tr key={a.id} className="is-new"><th scope="row">{a.name}</th>{d.years.map((y, i) => <td key={y}>{i < a.years ? money(a.hit) : "–"}</td>)}<td><button type="button" onClick={() => setAdds((x) => x.filter((q) => q !== a))}>Take off</button></td></tr>)}
            {d.players.map((p) => {
              const m = moves[p.id] || {};
              return (
                <tr key={p.id} className={m.out ? "is-out" : ""}>
                  <th scope="row">{p.name}<small>{p.pos}, {p.ovr} overall, {p.age}</small></th>
                  {d.years.map((y, i) => <td key={y} className={i < p.years ? "" : m.keep ? "is-kept" : "is-free"}>{i < p.years ? money(p.hit) : m.keep ? money(p.ask) : i === p.years ? p.rights || "Free" : "–"}</td>)}
                  <td><button type="button" aria-pressed={!!m.out} onClick={() => set(p.id, "out")}>{m.out ? "Put back" : "Move him"}</button>{p.years < 4 && !m.out ? <button type="button" aria-pressed={!!m.keep} className={m.keep ? "is-on" : ""} onClick={() => set(p.id, "keep")}>{m.keep ? "Kept" : `Keep at ${money(p.ask, 1)}`}</button> : null}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      {Math.abs(d.gap) > 0.05 ? <p className="dsk-note">{d.gap < 0 ? `This season ${money(-d.gap)} does not count, for players on injured reserve.` : `This season ${money(d.gap)} more goes to buyouts, retained pay and players in the minors.`}</p> : null}
    </>
  );
}

/* ---------------------------------------------------------------- Draft Class */
function Mock({ d, act, busy }) {
  const [shown, setShown] = useState(16);
  const run = useRef(0);
  const start = async () => {
    setShown(0);
    const out = await act({});
    if (!out) { setShown(16); return; }
    clearInterval(run.current);
    let n = 0;
    run.current = setInterval(() => { n += 1; setShown(n); if (n >= 16) clearInterval(run.current); }, 170);
  };
  useEffect(() => () => clearInterval(run.current), []);
  const rows = d.result;
  const mine = rows?.filter((r) => r.mine) || [];
  return (
    <>
      <div className="dsk-draw">
        <button type="button" className="is-go is-big" disabled={busy || shown < 16} onClick={start}>{rows ? "Draw again" : "Draw the lottery"}</button>
        <p>{rows && shown >= 16 ? (mine.length ? `You pick ${mine.map((m) => nth(m.pick)).join(" and ")}.` : "You have no pick in this lottery.") : "Today's standings, today's odds. It changes nothing."}</p>
        {d.tally.runs ? <small>{plural(d.tally.runs, "draw")} so far{d.tally.best ? `. You won it ${plural(d.tally.first, "time")}, your best pick was ${nth(d.tally.best)}` : ""}</small> : null}
      </div>
      <ol className="dsk-lot">
        {(rows || d.order).map((r, i) => {
          const hid = rows && 16 - i > shown;       // drawn from 16 up to 1
          return (
            <li key={r.team_id} className={`${r.mine ? "is-mine" : ""}${hid ? " is-hid" : ""}`}>
              <b>{i + 1}</b>
              {hid ? <span>…</span> : <><TeamLogo team={r.abbr} /><span>{r.team_name}{r.owner ? <em>Pick belongs to {r.owner}</em> : null}<small>{rows ? [r.prospect?.name, r.prospect?.pos].filter(Boolean).join(", ") : `${r.record}, ${r.odds}% at first overall`}</small></span>{rows && r.moved ? <i className={r.moved > 0 ? "is-up" : "is-down"}>{r.moved > 0 ? `Up ${r.moved}` : `Down ${-r.moved}`}</i> : null}</>}
            </li>
          );
        })}
      </ol>
    </>
  );
}

/* ---------------------------------------------------------------- Stats */
const Bar = ({ r }) => (
  <li>
    <Man p={r}>{r.team}, {r.have} {r.what}{r.career ? " in his career" : ""}</Man>
    <i><u style={{ width: `${r.share}%` }} /></i>
    <b>{r.mark}<small>{r.what}</small></b>
    <span>{r.need} to go<small>about {plural(r.games, "game")}</small></span>
  </li>
);
function Chase({ d }) {
  return (
    <>
      <section><h3>Your club</h3>{d.mine.length ? <ul className="dsk-bars">{d.mine.map((r) => <Bar key={r.id} r={r} />)}</ul> : <None>Nobody is within 30 games of a round number.</None>}</section>
      <section><h3>Around the league</h3>{d.league.length ? <ul className="dsk-bars">{d.league.map((r) => <Bar key={r.id} r={r} />)}</ul> : <None>Too early in the season. Look again in December.</None>}</section>
      {d.done.length ? <section><h3>Already there</h3><ul className="dsk-log">{d.done.map((r) => <li key={r.id + r.what}><b>{r.mark} {r.what}</b><span>{r.name}, {r.team}{r.career ? ", career" : ""}</span></li>)}</ul></section> : null}
    </>
  );
}

/* ---------------------------------------------------------------- League Operations */
function Appeal({ d, act, busy }) {
  if (!d.bans.length) return <><None>None of your players is suspended.</None>{d.past.length ? <section><h3>Past hearings</h3><ul className="dsk-log">{d.past.map((x) => <li key={x.name + x.line} className={x.won ? "is-right" : "is-wrong"}><b>{x.won ? "Won" : "Lost"}</b><span>{x.name}. {x.line}</span></li>)}</ul></section> : null}</>;
  return d.bans.map((b) => (
    <section key={b.incident} className="dsk-ban">
      <Man p={b}>{b.reason}. {b.detail}</Man>
      <dl><div><dt>Ban</dt><dd>{plural(b.ban, "game")}</dd></div><div><dt>Left</dt><dd>{plural(b.left, "game")}</dd></div><div><dt>Record</dt><dd>{b.first ? "Clean" : "Banned before"}</dd></div></dl>
      {b.verdict ? <p className={`dsk-verdict ${b.verdict.won ? "is-won" : "is-lost"}`}>{b.verdict.won ? "Appeal won" : "Appeal lost"}. {b.verdict.line}</p> : !b.league ? <p className="dsk-note">Your club sat him down, not the league. There is nothing to appeal.</p> : (
        <><h3>What will you argue? You get one hearing</h3>
          <div className="dsk-picks">{d.arguments.map((a) => <button key={a.key} type="button" disabled={busy} onClick={() => act({ incident: b.incident, argument: a.key })}><strong>{a.name}</strong><small>{a.text}</small></button>)}</div></>
      )}
    </section>
  ));
}

/* ---------------------------------------------------------------- Free Agency */
function Watch({ d, act, busy }) {
  const [price, setPrice] = useState({});
  const set = (p) => act({ player_id: p.id, price: Number(price[p.id] || Math.max(0.85, p.ask * 0.85).toFixed(2)) });
  return (
    <>
      <p className="dsk-lead">Asking prices fall the longer a player waits. Name what you would pay and you are told the day he gets there.</p>
      <section>
        <h3>You are watching <small>{d.watching.length} of {d.max}</small></h3>
        {d.watching.length ? <ul className="dsk-rows">{d.watching.map((p) => <li key={p.id} className={p.hit ? "is-hit" : p.gone ? "is-gone" : ""}>{p.gone ? <span>{p.name}<small>Signed somewhere else</small></span> : <Man p={p}>{p.pos}, {p.ovr} overall. Asks for {money(p.ask)}{p.first > p.ask ? `, was ${money(p.first)}` : ""}</Man>}<b>{p.hit ? "At your price" : `Your price ${money(p.price)}`}</b><button type="button" disabled={busy} onClick={() => act({ do: "drop", player_id: p.id })}>Stop</button></li>)}</ul> : <None>Nobody yet.</None>}
      </section>
      <section>
        <h3>On the market</h3>
        {d.pool.length ? <ul className="dsk-rows">{d.pool.map((p) => (
          <li key={p.id}><Man p={p}>{p.pos}, {p.ovr} overall, {p.age}. Asks for {money(p.ask)}</Man>
            <label>Your price, $M<input inputMode="decimal" value={price[p.id] ?? Math.max(0.85, p.ask * 0.85).toFixed(2)} onChange={(e) => setPrice({ ...price, [p.id]: e.target.value.replace(/[^\d.]/g, "") })} /></label>
            <button type="button" className="is-go" disabled={busy} onClick={() => set(p)}>Watch</button></li>
        ))}</ul> : <None>The market is empty.</None>}
      </section>
    </>
  );
}

/* ---------------------------------------------------------------- Storylines */
function Letter({ d, act, busy }) {
  const [pick, setPick] = useState("");
  const l = d.letter;
  return (
    <>
      {l ? (
        <section className="dsk-letter"><small>{l.date}</small><h3>Dear fans,</h3><p>{l.name}.</p><b className={l.result ? `is-${l.result}` : ""}>{l.result ? (l.result === "kept" ? "Promise kept" : "Promise broken") : l.progress}</b></section>
      ) : d.can ? (
        <>
          <p className="dsk-lead">One letter a season. The fans like it today. They judge you on it when the season ends.</p>
          <div className="dsk-picks">{d.choices.map((c) => <button key={c.key} type="button" aria-pressed={pick === c.key} className={pick === c.key ? "is-on" : ""} onClick={() => setPick(c.key)}><strong>{c.name}</strong><span>{c.kept || c.broken ? `Today +${c.now}. Kept +${c.kept}. Broken ${c.broken}` : `Today +${c.now}. Nobody can hold you to it`}</span></button>)}</div>
          <button type="button" className="is-go is-big" disabled={busy || !pick} onClick={() => act({ key: pick })}>Send the letter</button>
        </>
      ) : <None>{d.why}</None>}
      {d.past.length ? <section><h3>Old letters</h3><ul className="dsk-log">{d.past.map((x) => <li key={x.season} className={x.result === "kept" ? "is-right" : "is-wrong"}><b>{x.result === "kept" ? "Kept" : "Broken"}</b><span>{x.name}</span><em>{x.season}</em></li>)}</ul></section> : null}
    </>
  );
}

/* ---------------------------------------------------------------- AHL lines */
function Ladder({ d, act, busy }) {
  return (
    <>
      <p className="dsk-lead">When a player is hurt and nobody can cover, the first name here comes up on his own. You are asked only if the list is empty.</p>
      <div className="dsk-three">
        {d.groups.map((g) => (
          <section key={g.key}>
            <h3>{g.name}</h3>
            {g.order.length ? <ol className="dsk-order">{g.order.map((p, i) => (
              <li key={p.id}><b>{i + 1}</b><Man p={p}>{p.pos}, {p.ovr} overall{p.hurt ? ", hurt" : ""}</Man>
                <span>{i ? <button type="button" disabled={busy} aria-label={`Move ${p.name} up`} onClick={() => act({ group: g.key, player_id: p.id, do: "up" })}>Up</button> : null}<button type="button" disabled={busy} aria-label={`Take ${p.name} off`} onClick={() => act({ group: g.key, player_id: p.id, do: "drop" })}>Off</button></span></li>
            ))}</ol> : <None>Empty. You will be asked.</None>}
            <h4>Add</h4>
            <ul className="dsk-add-list">{g.rest.map((p) => <li key={p.id}><button type="button" disabled={busy} onClick={() => act({ group: g.key, player_id: p.id, do: "add" })}>{p.name}<small>{p.pos}, {p.ovr}, age {p.age}</small></button></li>)}</ul>
          </section>
        ))}
      </div>
    </>
  );
}

/* ---------------------------------------------------------------- Franchise Identity */
function Thirds({ d, act, busy }) {
  return (
    <>
      <p className="dsk-lead">{d.ready ? `Pick up to ${d.max} home nights. You wear it on the ice and the shop sells out. A third of the money goes to your building fund. After six nights each one sells less.` : "You have no third jersey yet. Draw one in the Design Studio, then pick your nights here."}</p>
      <div className="dsk-draw"><p>{d.used} of {d.max} nights picked</p>{d.worn ? <small>Worn {plural(d.worn, "time")}. {money(d.sold)} of sweaters sold</small> : null}</div>
      {d.games.length ? <ul className="dsk-nights">{d.games.map((g) => (
        <li key={g.day}><button type="button" disabled={busy || !d.ready || (!g.on && d.used >= d.max)} aria-pressed={g.on} className={g.on ? "is-on" : ""} onClick={() => act({ day: g.day })}><TeamLogo team={g.abbr} /><span>{g.foe}<small>{g.date}</small></span><b>{g.on ? "Wearing it" : `Sells ${money(g.sells)}`}</b></button></li>
      ))}</ul> : <None>No home games left.</None>}
      {d.log.length ? <section><h3>So far</h3><ul className="dsk-log">{d.log.map((x) => <li key={x.date}><b>{money(x.sold)}</b><span>{x.foe}, {x.date}</span></li>)}</ul></section> : null}
    </>
  );
}

/* ---------------------------------------------------------------- Franchise Command */
function Stops({ d, act, busy }) {
  return (
    <>
      <p className="dsk-lead">Long sims stop the day one of these happens. Injuries that need you, trade demands and Deadline Day always stop.</p>
      <div className="dsk-picks is-two">{d.rules.map((r) => <button key={r.key} type="button" disabled={busy} aria-pressed={r.on} className={r.on ? "is-on" : ""} onClick={() => act({ key: r.key })}><strong>{r.name}</strong><span>{r.text}</span><small>{r.on ? "Stops the sim" : "Off"}</small></button>)}</div>
      {d.last ? <p className="dsk-note">Last stop: {d.last}.</p> : null}
    </>
  );
}

/* ---------------------------------------------------------------- Europe */
function Visits({ d, act, busy }) {
  const row = (p) => (
    <li key={p.id}><Man p={p}>{p.pos}, {p.ovr} overall{p.ceiling ? `, could reach ${p.ceiling}` : ""}, age {p.age}, {p.club}</Man>
      <span className="dsk-pips" role="img" aria-label={`${p.n} of ${d.max} visits`}>{Array.from({ length: d.max }, (_, i) => <i key={i} className={i < p.n ? "is-on" : ""} />)}</span>
      {p.off ? <b>{p.off}% cheaper</b> : null}
      {p.signable ? <b className="is-free">Can sign now</b> : null}
      <button type="button" className="is-go" disabled={busy || d.wait > 0 || p.n >= d.max} onClick={() => act({ player_id: p.id })}>{p.n >= d.max ? "Won over" : "Visit him"}</button></li>
  );
  return (
    <>
      <p className="dsk-lead">One trip every {d.gap} days. Each visit cuts what he asks you for by {d.off}%, makes him keener on your club, and shows you his real ceiling.</p>
      <div className="dsk-draw"><p>{d.wait ? `Next trip in ${plural(d.wait, "day")}` : "You can fly today"}</p></div>
      {d.mine.length ? <section><h3>Players you have seen</h3><ul className="dsk-rows">{d.mine.map(row)}</ul></section> : null}
      <section><h3>Worth the flight</h3>{d.pool.length ? <ul className="dsk-rows">{d.pool.map(row)}</ul> : <None>Nobody in Europe stands out right now.</None>}</section>
    </>
  );
}

/* ---------------------------------------------------------------- Trade Desk */
function Fit({ d, act, busy }) {
  const [club, setClub] = useState("");
  const r = d.result;
  const at = d.clubs.find((c) => c.id === club);
  return (
    <>
      <p className="dsk-lead">Pick anybody in the league and see what he would change on your club, before you call.</p>
      <div className="dsk-add">
        <select aria-label="Club" value={club} onChange={(e) => setClub(e.target.value)}><option value="">Pick a club</option>{d.clubs.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}</select>
        <select aria-label="Player" disabled={!at || busy} value={r && at?.players.some((p) => p.id === r.id) ? r.id : ""} onChange={(e) => e.target.value && act({ player_id: e.target.value })}><option value="">Pick a player</option>{at?.players.map((p) => <option key={p.id} value={p.id}>{p.name}, {p.pos}, {p.ovr}</option>)}</select>
      </div>
      {r ? (
        <section className="dsk-ban">
          <Man p={r}>{r.pos}, {r.ovr} overall, {r.age}, {r.club}{r.line ? `. ${r.line}` : ""}</Man>
          <div className="dsk-fit">
            <div><small>Where he plays</small><strong>{r.spot}</strong><span>{r.pushed ? `${r.pushed} moves down` : "Nobody moves down"}. {nth(r.at_pos)} best {r.pos} you would have{r.pos_men.length ? `, with ${r.pos_men.join(", ")}` : ""}.</span></div>
            <div className={r.to < r.from ? "is-up" : ""}><small>Your {r.word}</small><strong>{r.from === r.to ? `Still ${nth(r.to)}` : `${nth(r.from)} to ${nth(r.to)}`}</strong><span>Rank in the league, if you give up nobody at that position.</span></div>
            <div className={r.left < 0 ? "is-down" : ""}><small>Your cap</small><strong>{r.left < 0 ? `${money(-r.left)} short` : `${money(r.left)} left`}</strong><span>He costs {money(r.hit)} for {plural(Math.max(1, r.years), "more year")}. You have {money(r.room)}.</span></div>
            <div><small>Keeping him</small><strong>{money(r.ask)}</strong><span>A year is what he would ask you for if he signed today.</span></div>
          </div>
        </section>
      ) : null}
    </>
  );
}

/* ---------------------------------------------------------------- Team chemistry */
const knowWord = (v) => (v >= 80 ? "Know each other blind" : v >= 65 ? "Know each other well" : v >= 50 ? "Getting used to each other" : "Hardly know each other");
function Pairs({ d, act, busy }) {
  const [a, setA] = useState("");
  const [b, setB] = useState("");
  const taken = new Set(d.pairs.flatMap((x) => [x.a.id, x.b.id]));
  const free = d.men.filter((p) => !taken.has(p.id));
  const first = free.find((p) => p.id === a);
  const mates = first ? free.filter((p) => p.id !== a && p.side === first.side).sort((x, y) => d.know[a][x.id] - d.know[a][y.id]) : [];
  const mate = mates.find((p) => p.id === b);
  return (
    <>
      <p className="dsk-lead">Two players who know each other play better together. Partners get closer on every day without a game, even when they are on different lines.</p>
      {d.pairs.length ? (
        <ul className="dsk-pairs">
          {d.pairs.map((x) => (
            <li key={x.a.id}>
              <Man p={x.a}>{x.a.pos}, {x.a.ovr} overall</Man><Man p={x.b}>{x.b.pos}, {x.b.ovr} overall</Man>
              <div className="dsk-know"><i><b style={{ width: `${x.know}%` }} /></i><strong>{x.know}</strong><small>{x.full ? "Practice cannot teach them more. Free the spot." : `${knowWord(x.know)}. ${x.days ? `Up from ${x.start} in ${plural(x.days, "practice")}.` : "First practice is on your next day off."}`}</small></div>
              <button type="button" disabled={busy} onClick={() => act({ do: "stop", a: x.a.id, b: x.b.id })}>Stop</button>
            </li>
          ))}
        </ul>
      ) : <None>Nobody has a practice partner yet.</None>}
      {d.pairs.length < d.max ? (
        <section>
          <h3>Pair two up</h3>
          <div className="dsk-add">
            <select aria-label="First player" value={first ? a : ""} onChange={(e) => { setA(e.target.value); setB(""); }}><option value="">Pick a player</option>{free.map((p) => <option key={p.id} value={p.id}>{p.name}, {p.pos}</option>)}</select>
            <select aria-label="Partner" disabled={!first} value={mate ? b : ""} onChange={(e) => setB(e.target.value)}><option value="">Pick a partner</option>{mates.map((p) => <option key={p.id} value={p.id}>{p.name}, {p.pos}, now {d.know[a][p.id]}</option>)}</select>
            <button type="button" className="is-go" disabled={!mate || busy} onClick={() => act({ do: "add", a, b }).then((r) => { if (r) { setA(""); setB(""); } })}>Practise together</button>
          </div>
        </section>
      ) : <p className="dsk-lead">Your coaches can run {d.max} pairs at a time.</p>}
    </>
  );
}

/* ---------------------------------------------------------------- Team Needs */
function Shop({ d, act, busy }) {
  const { setScreen, setPendingTradeSeed } = useGameUI();
  const at = d.spots.find((x) => x.key === d.spot);
  return (
    <>
      <nav className="dsk-days" aria-label="Position">
        {d.spots.map((x) => <button key={x.key} type="button" disabled={busy} aria-pressed={x.key === d.spot} className={x.key === d.spot ? "is-on" : ""} onClick={() => act({ spot: x.key })}>{x.name}<small>{nth(x.rank)} of 32</small></button>)}
      </nav>
      <p className="dsk-lead">{d.now ? `Everybody here is better than ${d.now}, the last man in your ${at.name.toLowerCase()} group.` : `You do not have enough men at ${at.name.toLowerCase()}.`} You have {money(d.room)} in cap space. The price is the man of yours a fair trade would cost.</p>
      {d.men.length ? (
        <ul className="dsk-shop">
          {d.men.map((p) => (
            <li key={p.id}>
              <Man p={p}>{p.pos}, {p.ovr} overall, {p.age}, {p.club}</Man>
              <div><small>Contract</small><strong>{money(p.hit)}</strong><span>{p.years ? plural(p.years, "year") : "Ends this summer"}{p.fits ? "" : `. You are ${money(p.short)} short`}</span></div>
              <div><small>Price</small><strong>{p.above ? "More than any man you have" : p.like ? `About ${p.like}` : "Work it out in talks"}</strong></div>
              <button type="button" className="is-go" onClick={() => { setPendingTradeSeed({ partnerId: p.team_id, playerId: p.id }); setScreen(SCREENS.TRADE); }}>Call their GM</button>
            </li>
          ))}
        </ul>
      ) : <None>Nobody around the league would clearly help here for the cap space you have.</None>}
    </>
  );
}

/* ---------------------------------------------------------------- Stats Central */
const band = (v) => (v >= 70 ? "is-top" : v >= 40 ? "is-mid" : "is-low");
function Versus({ d, act, busy }) {
  const [clubs, setClubs] = useState(d.at);
  useEffect(() => setClubs(d.at), [d]);
  const [x, y] = d.wins;
  const lead = x === y ? "They come out level." : `${(x > y ? d.a : d.b).name} is ahead in ${Math.max(x, y)} of ${d.of}.`;
  const pick = (i, who) => {
    const club = d.clubs.find((c) => c.id === clubs[i]);
    const id = i ? d.b.id : d.a.id;
    return (
      <section className="dsk-corner">
        <div className="dsk-add">
          <select aria-label={i ? "Second club" : "First club"} value={clubs[i]} onChange={(e) => setClubs(i ? [clubs[0], e.target.value] : [e.target.value, clubs[1]])}>{d.clubs.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}</select>
          <select aria-label={i ? "Second player" : "First player"} disabled={busy} value={club?.players.some((p) => p.id === id) ? id : ""} onChange={(e) => e.target.value && act(i ? { a: d.a.id, b: e.target.value } : { a: e.target.value, b: d.b.id })}><option value="">Pick a player</option>{club?.players.map((p) => <option key={p.id} value={p.id}>{p.name}, {p.pos}</option>)}</select>
        </div>
        <Man p={who}>{who.pos}, {who.ovr} overall, {who.age}</Man>
        <p>{who.line}. {money(who.hit)} for {plural(Math.max(1, who.years), "more year")}{who.worth != null ? `, worth ${money(who.worth)}` : ""}.</p>
      </section>
    );
  };
  return (
    <>
      <div className="dsk-two">{pick(0, d.a)}{pick(1, d.b)}</div>
      {d.rows.length ? (
        <>
          <p className="dsk-verdict">{lead}</p>
          <ul className="dsk-vs">
            {d.rows.map((r) => (
              <li key={r.key}>
                <b className={r.win === "a" ? "is-win" : ""}>{r.a}</b>
                <i className="is-left"><u className={band(r.pa)} style={{ width: `${Math.max(2, r.pa)}%` }} /></i>
                <span>{r.label}</span>
                <i><u className={band(r.pb)} style={{ width: `${Math.max(2, r.pb)}%` }} /></i>
                <b className={r.win === "b" ? "is-win" : ""}>{r.b}</b>
              </li>
            ))}
          </ul>
          <p className="dsk-lead">A full bar is the best in the league at that position. Rates are per 60 minutes.</p>
        </>
      ) : <None>One of them has not played enough games this season.</None>}
    </>
  );
}

/* ---------------------------------------------------------------- Trade Desk */
const HOW = { done: "Done", yes: "They said yes", no: "Turned down" };
function Calls({ d, close }) {
  const { setScreen, setPendingTradeSeed } = useGameUI();
  if (!d.rows.length) return <None>You have not made an offer yet. Every one you send is written down here.</None>;
  return (
    <>
      <p className="dsk-lead">{plural(d.made, "offer")}, {d.done} done, {d.no} turned down</p>
      <ul className="dsk-calls">
        {d.rows.map((r, i) => (
          <li key={i} className={`is-${r.how}`}>
            <div><strong>{r.name}</strong><span>{r.date}</span></div>
            <p><b>{r.how === "done" ? "You gave" : "You offered"}</b> {r.give.join(", ") || "Nothing"}</p>
            <p><b>{r.how === "done" ? "You got" : "You asked for"}</b> {r.get.join(", ") || "Nothing"}</p>
            <div><mark>{HOW[r.how]}</mark>{r.why ? <span>{r.why}</span> : null}</div>
            {r.again ? <button type="button" onClick={() => { setPendingTradeSeed({ partnerId: r.club, playerId: r.again }); setScreen(SCREENS.TRADE); close(); }}>Try again</button> : null}
          </li>
        ))}
      </ul>
    </>
  );
}

/* ---------------------------------------------------------------- Legacy Hall */
function Four({ d, act, busy }) {
  const [ids, setIds] = useState([]);
  const flip = (id) => setIds((l) => (l.includes(id) ? l.filter((x) => x !== id) : l.length < 4 ? [...l, id] : l));
  const wall = (men) => <ol className="dsk-wall">{men.map((p) => <li key={p.id}><Face p={p} /><strong>{p.name}</strong><span>{p.line}</span></li>)}</ol>;
  if (d.locked) {
    return (
      <>
        <h3>Your four</h3>
        {wall(d.mine)}
        <h3>The four the fans would pick</h3>
        {wall(d.fans)}
        <p className="dsk-lead">You agree on {d.agree} of 4. You can change the wall next season.</p>
      </>
    );
  }
  return (
    <>
      <p className="dsk-lead">Name the four players who stand for this club. They go on the wall outside the rink. Fans like it when you agree with them.</p>
      {d.mine.length ? <><h3>On the wall now</h3>{wall(d.mine)}</> : null}
      <ul className="dsk-greats">
        {d.men.map((p) => (
          <li key={p.id}><button type="button" aria-pressed={ids.includes(p.id)} className={ids.includes(p.id) ? "is-on" : ""} onClick={() => flip(p.id)}><Man p={p}>{p.pos}, {p.line}{p.hung ? ", number retired" : ""}</Man></button></li>
        ))}
      </ul>
      <button type="button" className="is-go" disabled={busy || ids.length !== 4} onClick={() => act({ ids })}>{ids.length === 4 ? "Put them on the wall" : `Pick ${4 - ids.length} more`}</button>
    </>
  );
}

const DESKS = {
  four: ["The club's four", Four],
  calls: ["Call log", Calls],
  versus: ["Compare two players", Versus],
  pairs: ["Practice partners", Pairs], shop: ["Shopping list", Shop],
  ladder: ["Call-up order", Ladder], thirds: ["Third jersey nights", Thirds], stops: ["Stop the sim when", Stops], visits: ["Visits to Europe", Visits], fit: ["Would he fit?", Fit],
  plan: ["Game plan", Plan], nets: ["Goalie dates", Nets], stint: ["AHL conditioning loan", Stint], planner: ["Four-year cap plan", Planner], mock: ["Mock lottery", Mock],
  chase: ["The chase", Chase], appeal: ["Suspension appeals", Appeal], watch: ["Price watch", Watch], letter: ["Letter to the fans", Letter],
};

function Desk({ name, onClose, onChanged }) {
  const [title, Body] = DESKS[name];
  const [d, setD] = useState(null);
  const [say, setSay] = useState(["", false]);
  const [busy, setBusy] = useState(false);
  const box = useRef(null);
  const changed = useRef(false);
  useEffect(() => {      // the page behind stays where it is
    const was = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    return () => { document.body.style.overflow = was; };
  }, []);
  const close = useCallback(() => { if (changed.current) onChanged?.(); onClose(); }, [onChanged, onClose]);
  useEffect(() => {
    let live = true;
    api.get(`/api/franchise/desk/${name}`).then(({ data }) => live && setD(data)).catch((e) => live && setSay([e?.response?.status === 404 ? "Restart the game server to use this." : "It did not load. Close it and try again.", true]));
    box.current?.focus();
    return () => { live = false; };
  }, [name]);
  useEffect(() => {
    const esc = (e) => { if (e.key === "Escape") { e.stopPropagation(); close(); } };
    window.addEventListener("keydown", esc, true);
    return () => window.removeEventListener("keydown", esc, true);
  }, [close]);
  const act = async (body) => {
    setBusy(true);
    try {
      const { data } = await api.post(`/api/franchise/desk/${name}`, body);
      setD(data.desk);
      setSay([data.message || "", false]);
      changed.current = changed.current || name === "stint" || name === "appeal";
      return data;
    } catch (e) {
      setSay([e?.response?.data?.detail || "That did not work. Try again.", true]);
      return null;
    } finally { setBusy(false); }
  };
  return createPortal(
    <div className="dsk" role="dialog" aria-modal="true" aria-label={title} onClick={(e) => { if (e.target === e.currentTarget) close(); }}>
      <div className="dsk-box" ref={box} tabIndex={-1}>
        <header><h2>{title}</h2><button type="button" onClick={close}>Close</button></header>
        {say[0] ? <p className={`dsk-say${say[1] ? " is-bad" : ""}`} role="status">{say[0]}</p> : null}
        <div className="dsk-body">{d ? (d.open ? <Body d={d} act={act} busy={busy} close={close} /> : <None>{d.why}</None>) : say[1] ? null : <None>Loading</None>}</div>
      </div>
    </div>, document.body);
}

/** The button a screen shows for one of these jobs. */
export default function DeskButton({ name, children, className = "", onChanged }) {
  const [open, setOpen] = useState(false);
  const close = useCallback(() => setOpen(false), []);
  return (
    <>
      <button type="button" className={`dsk-open ${className}`} onClick={() => setOpen(true)}>{children || DESKS[name][0]}</button>
      {open ? <Desk name={name} onClose={close} onChanged={onChanged} /> : null}
    </>
  );
}
