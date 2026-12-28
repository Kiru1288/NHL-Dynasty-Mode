import React, { useMemo, useState } from "react";
import { OAR_FLAG_URL, flagApiUrl } from "../../utils/countryFlags";

/* GM Office, "National team": answer a country, pick its roster, then set up each game. */

const POS = { F: "Forwards", D: "Defence", G: "Goalies" };
const TOP = { F: 12, D: 6, G: 1 };
const PARTS = [["attack", "F", "Attack"], ["defence", "D", "Defence"], ["goal", "G", "In goal"]];

function Flag({ n, size = 44 }) {
  const iso = String(n?.flag || "").toUpperCase();
  const src = iso === "OAR" ? OAR_FLAG_URL : iso ? flagApiUrl(iso, size >= 40 ? 64 : 48) : null;
  return src ? <img className="nat-flag" src={src} alt="" width={size} height={Math.round(size * 0.72)} /> : null;
}

const mean = (rows, pos) => {
  const v = rows.filter((r) => r.pos === pos).map((r) => r.ovr).sort((a, b) => b - a).slice(0, TOP[pos]);
  return v.length ? v.reduce((a, b) => a + b, 0) / v.length : 0;
};
const line = (r) => {
  if (!r.gp) return "No NHL games";
  return r.pos === "G" ? `${r.gp} games, ${r.sv ? r.sv.toFixed(3).replace(/^0/, "") : "–"}` : `${r.gp} games, ${r.g} goals, ${r.pts} points`;
};

function Offers({ o, send }) {
  return (
    <section className="nat-offers">
      <header>
        <h2>{o.event}: {o.rows.length === 1 ? "one country wants you" : `${o.rows.length} countries want you`}</h2>
        <p>You keep your club. {o.expires_text ? `Answer by ${o.expires_text}.` : "Answer before the second round starts."}</p>
      </header>
      <div className="nat-cards">
        {o.rows.map((r) => (
          <article key={r.code}>
            <div className="nat-who"><Flag n={r} size={64} /><div><h3>{r.name}</h3><p>{r.again ? "They want you back. " : ""}Ranked {r.rank} of {r.of}</p></div></div>
            <p className="nat-goal"><small>What they ask</small><b>{r.goal}</b></p>
            <ul>{r.stars.map((p) => <li key={p.name}><b>{p.ovr}</b><span>{p.name}</span><em>{p.club}</em></li>)}</ul>
            <p>{r.yours ? `${r.yours} of your own players would make this team.` : "None of your own players would make this team."}</p>
            <button type="button" className="gmo-btn gmo-btn--go" onClick={() => send({ do: "take", code: r.code })}>Run {r.name}</button>
          </article>
        ))}
      </div>
      <button type="button" className="gmo-btn" onClick={() => send({ do: "decline" })}>Say no to {o.rows.length === 1 ? "them" : "all of them"}</button>
    </section>
  );
}

function Picker({ j, send }) {
  const [ids, setIds] = useState(j.picks);
  const [pos, setPos] = useState("F");
  const byId = useMemo(() => Object.fromEntries(j.pool.map((p) => [p.id, p])), [j.pool]);
  const mine = ids.map((i) => byId[i]).filter(Boolean);
  const count = (g) => mine.filter((r) => r.pos === g).length;
  const total = j.need.F + j.need.D + j.need.G;
  const dirty = ids.join() !== j.picks.join();
  const full = mine.length === total;
  const flip = (p) => setIds((v) => (v.includes(p.id) ? v.filter((x) => x !== p.id) : count(p.pos) >= j.need[p.pos] ? v : [...v, p.id]));
  const fill = () => setIds((v) => {
    const out = [...v];
    j.staff.forEach((i) => {
      const p = byId[i];
      if (p && !out.includes(i) && out.filter((x) => byId[x]?.pos === p.pos).length < j.need[p.pos]) out.push(i);
    });
    return out;
  });
  const centres = mine.filter((r) => r.position === "C").length;
  const clubs = {};
  mine.forEach((r) => { if (r.pos !== "G" && r.team_id) clubs[r.team_id] = (clubs[r.team_id] || 0) + 1; });
  const pairs = Object.values(clubs).reduce((a, k) => a + (k * (k - 1)) / 2, 0);

  return (
    <div className="nat-pick">
      <section className="nat-pool">
        <nav>
          {Object.keys(POS).map((g) => (
            <button type="button" key={g} className={pos === g ? "is-on" : ""} onClick={() => setPos(g)}>{POS[g]} <b>{count(g)}/{j.need[g]}</b></button>
          ))}
        </nav>
        <ol>
          {j.pool.filter((p) => p.pos === pos).map((p) => {
            const on = ids.includes(p.id);
            const shut = !on && count(p.pos) >= j.need[p.pos];
            return (
              <li key={p.id}>
                <button type="button" aria-pressed={on} className={on ? "is-on" : ""} disabled={shut} onClick={() => flip(p)}>
                  <strong>{p.ovr}</strong>
                  <span><b>{p.name}</b><em>{p.position}, {p.club}, age {p.age}{p.yours ? <i>Your player</i> : null}</em></span>
                  <small>{line(p)}</small>
                  <u>{on ? "✓ In" : shut ? "Full" : "Pick"}</u>
                </button>
              </li>
            );
          })}
        </ol>
      </section>
      <aside className="nat-team">
        <h3>Your team <b>{mine.length} of {total}</b></h3>
        <p>{j.due_text ? `Due ${j.due_text}. ` : "Due before the second round of the playoffs. "}Your staff fills any spot you leave open.</p>
        <div className="nat-parts">
          {PARTS.map(([k, g, label]) => {
            const v = mean(mine, g);
            const best = Math.max(...j.field.map((f) => f[k]));
            const rank = 1 + j.field.filter((f) => f[k] > v).length;
            return <div key={k}><small>{label}</small><strong>{v ? v.toFixed(0) : "–"}</strong><span>{v ? `${rank} of ${j.field.length + 1}` : "Nobody yet"}</span><em>Best rival {best.toFixed(0)}</em></div>;
          })}
        </div>
        <ul className="nat-notes">
          <li className={centres >= 4 ? "is-good" : "is-bad"}><b>{centres} centres</b>{centres >= 4 ? "Enough for four lines" : "Take at least 4 or you score less"}</li>
          <li className={pairs ? "is-good" : ""}><b>{pairs} pairs of club teammates</b>Each pair helps you score, up to 10</li>
        </ul>
        <div className="job-row">
          <button type="button" className="gmo-btn gmo-btn--go" disabled={!dirty} onClick={() => send({ do: "picks", ids })}>{dirty ? "Save the team" : full ? "Team saved" : "Saved so far"}</button>
          {!full ? <button type="button" className="gmo-btn" onClick={fill}>Fill the rest for me</button> : null}
          {ids.length ? <button type="button" className="gmo-btn" onClick={() => setIds([])}>Clear</button> : null}
        </div>
        {j.said_no.length ? <p><b>Said no:</b> {j.said_no.map((p) => `${p.name} (${p.ovr})`).join(", ")}.</p> : null}
        <p>Players you leave out are hurt by it, your own most of all. Players you take are keener to sign with your club later.</p>
      </aside>
    </div>
  );
}

function NextGame({ j, styles, send }) {
  const n = j.next;
  const name = Object.fromEntries(styles.map((s) => [s.key, s.name]));
  return (
    <section className="nat-next">
      <header>
        <small>Next game: {n.date}, {n.label}</small>
        <h2><Flag n={j} /> {j.name} <i>v</i> <Flag n={n.opp} /> {n.opp.name}</h2>
        <dl>{PARTS.map(([k, , label]) => <div key={k}><dt>{label}</dt><dd><b>{n.ratings[k].toFixed(0)}</b> v {n.opp_ratings[k].toFixed(0)}</dd></div>)}</dl>
      </header>
      <div>
        <h3>How do you play?</h3>
        <p>{n.opp.name} usually plays this way: <b>{name[n.usual]}</b>. They change it about one game in four.</p>
        <div className="nat-opts">
          {styles.map((s) => (
            <button type="button" key={s.key} aria-pressed={n.style === s.key} className={n.style === s.key ? "is-on" : ""} onClick={() => send({ do: "plan", style: s.key, goalie: n.goalie })}>
              <b>{s.name}</b><span>{s.text}</span>{s.beats === n.usual ? <em>Good against {n.opp.name}</em> : null}
            </button>
          ))}
        </div>
      </div>
      <div>
        <h3>Who starts in goal?</h3>
        <div className="nat-opts">
          {n.goalies.map((g) => (
            <button type="button" key={g.id} aria-pressed={n.goalie === g.id} className={n.goalie === g.id ? "is-on" : ""} onClick={() => send({ do: "plan", style: n.style, goalie: g.id })}>
              <b>{g.name}, {g.ovr}</b>
              <span>{g.gp ? `${g.gp} ${g.gp === 1 ? "game" : "games"} here, ${g.sv_pct ? g.sv_pct.toFixed(3).replace(/^0/, "") : "–"}` : "Has not played here yet"}</span>
              <em className={`is-${g.form}`}>{{ sharp: "Sharp in practice", off: "Looks off in practice", normal: "Normal in practice" }[g.form]}</em>
            </button>
          ))}
        </div>
      </div>
    </section>
  );
}

function Live({ j, styles, send }) {
  return (
    <>
      {j.next ? <NextGame key={j.next.date} j={j} styles={styles} send={send} /> : j.stage === "live" && !j.games.length ? (
        <section className="nat-box"><h2>{j.name} is named</h2><p>{j.kind === "worlds" ? "The World Championship runs during the playoffs. The result comes when it ends." : `The first game comes after ${j.start_text}. You set up each game the day before.`}</p></section>
      ) : null}
      <div className="nat-low">
        {j.games.length ? (
          <section>
            <h3>Your games</h3>
            <ol className="nat-games">
              {j.games.map((g) => (
                <li key={g.id} className={g.us > g.them ? "is-good" : "is-bad"}>
                  <strong>{g.us}-{g.them}</strong><Flag n={g.opp} size={30} /><span><b>{g.opp.name}{g.decided === "REG" ? "" : g.decided === "OT" ? ", overtime" : ", shootout"}</b><em>{g.date}, {g.label}</em>{g.goals.length ? <em>{g.goals.join(", ")}</em> : null}</span>
                </li>
              ))}
            </ol>
          </section>
        ) : null}
        {j.group ? (
          <section>
            <h3>{j.group.name === "RR" ? "Table" : `Group ${j.group.name}`}</h3>
            <table className="nat-table">
              <thead><tr><th>Team</th><th>Games</th><th>Goals</th><th>Points</th></tr></thead>
              <tbody>{j.group.rows.map((r) => <tr key={r.code} className={r.code === j.code ? "is-me" : ""}><td>{r.name}</td><td>{r.gp}</td><td>{r.gf}-{r.ga}</td><td><b>{r.pts}</b></td></tr>)}</tbody>
            </table>
          </section>
        ) : null}
        {j.cut.length || j.surprise.length ? (
          <section>
            <h3>What people say about your team</h3>
            <ul className="nat-notes">
              {j.surprise.map((p) => <li key={p.name} className="is-good"><b>{p.name}, {p.ovr}</b>Surprise pick, and thrilled{p.yours ? ". Plays for your club" : ""}</li>)}
              {j.cut.map((p) => <li key={p.name} className="is-bad"><b>{p.name}, {p.ovr}</b>Left out, and hurt{p.yours ? ". Plays for your club" : ""}</li>)}
            </ul>
          </section>
        ) : null}
        {j.team ? (
          <section className="is-wide">
            <h3>The team</h3>
            <ul className="nat-squad">
              {[...j.team].sort((a, b) => (b.pts || 0) - (a.pts || 0) || b.ovr - a.ovr).map((p) => (
                <li key={p.id}><b>{p.ovr}</b><span>{p.name}<em>{p.position}, {p.club}{p.yours ? ", yours" : ""}</em></span><small>{p.gp ? (p.pos === "G" ? `${p.w} wins` : `${p.g} g, ${p.a} a`) : ""}</small></li>
              ))}
            </ul>
          </section>
        ) : null}
      </div>
    </>
  );
}

export default function NationalDesk({ data, act, reload }) {
  const c = data.country;
  const j = c.job;
  const send = async (body) => { const r = await act({ action: "country", ...body }); if (r?.ok) reload(); };
  return (
    <div className="nat">
      {c.offers ? <Offers o={c.offers} send={send} /> : null}
      {j ? (
        <section className={`nat-head is-${j.stage}${j.stage === "done" ? (j.met ? " is-met" : " is-missed") : ""}`}>
          <Flag n={j} size={64} />
          <div><small>{j.event}</small><h2>{j.stage === "done" ? j.result : j.name}</h2></div>
          <p><small>{j.stage === "done" ? (j.met ? "Goal met" : "Goal missed") : "They ask you to"}</small><b>{j.goal}</b></p>
        </section>
      ) : null}
      {j?.stage === "pick" ? <Picker key={j.id + j.code} j={j} send={send} /> : null}
      {j && j.stage !== "pick" ? <Live j={j} styles={c.styles} send={send} /> : null}
      {!j && !c.offers ? (
        <section className="nat-box">
          <h2>No country has called yet</h2>
          <p>Countries look for a GM before every World Cup and Olympics, about three months ahead. A better name brings better teams. If your club misses the playoffs, a country may also ask you to its spring World Championship.</p>
          {c.next_event ? <p><b>Next big one: {c.next_event.name}, {new Date(`${c.next_event.start}T12:00:00`).toLocaleDateString(undefined, { month: "long", year: "numeric" })}.</b></p> : null}
        </section>
      ) : null}
      {c.history.length ? (
        <section className="nat-box">
          <h3>Your record with national teams</h3>
          <ol className="nat-hist">
            {c.history.map((h) => <li key={h.id} className={h.met ? "is-good" : "is-bad"}><Flag n={h} size={34} /><span><b>{h.text}</b><em>{h.name}, {h.event}</em></span><small>{h.w} wins, {h.l} losses</small></li>)}
          </ol>
        </section>
      ) : null}
    </div>
  );
}
