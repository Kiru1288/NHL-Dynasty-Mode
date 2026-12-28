import React, { useState } from "react";
import { TeamLogoMark } from "../../screens/statsCentral/cells";

/* GM Office, "Dream Cup": the best teams of your career in one bracket (backend: services/dream_cup.py). */

const ROUNDS = ["Quarterfinals", "Semifinals", "Final"];
const team = (t) => ({ team_id: t.team_id, id: t.team_id, abbreviation: t.abbr, abbr: t.abbr, name: t.club });
const year = (t) => t.key === "today" ? "today" : `${t.season}-${String((t.season + 1) % 100).padStart(2, "0")}`;
const nth = (n) => `${n}${n % 100 > 10 && n % 100 < 14 ? "th" : ["th", "st", "nd", "rd"][n % 10] || "th"}`;

function Side({ t, wins, won, out, odds, me }) {
  return (
    <div className={`drm-side${won ? " is-won" : ""}${out ? " is-out" : ""}${me ? " is-me" : ""}`}>
      {t ? <><TeamLogoMark team={team(t)} size="table" /><span><b>{t.club}</b>{year(t)}{t.friend ? ", your friend's team" : ""}</span><strong>{wins ?? (odds != null ? `${odds < 1 ? "<1" : odds}%` : "")}</strong></> : <span className="drm-tbd">Not known yet</span>}
    </div>
  );
}

function Bracket({ c }) {
  const n = c.rounds.length;
  const cols = ROUNDS.map((name, i) => {
    if (i < n) return { name, rows: c.rounds[i].map((r) => ({ keys: r.keys, wins: r.wins, w: r.winner })) };
    const keys = i === n ? c.alive : [];
    return { name, rows: Array.from({ length: 4 >> i }, (_, k) => ({ keys: [keys[2 * k], keys[2 * k + 1]] })) };
  });
  return (
    <div className="drm-cup">
      {cols.map((col, i) => (
        <section key={col.name} className={i > n ? "is-later" : ""}>
          <h3>{col.name}</h3>
          <div>{col.rows.map((r, k) => (
            <div key={k} className="drm-pair">
              {[0, 1].map((x) => <Side key={x} t={c.teams[r.keys[x]]} me={r.keys[x] === c.me} wins={r.wins?.[x]} won={r.w === x} out={r.w != null && r.w !== x} odds={i === n ? c.odds[r.keys[x]] : null} />)}
            </div>
          ))}</div>
        </section>
      ))}
    </div>
  );
}

function Series({ c }) {
  const mine = c.rounds.map((rows, i) => ({ i, r: rows.find((x) => x.keys.includes(c.me)) })).filter((x) => x.r).pop();
  if (!mine) return null;
  const { r, i } = mine;
  const my = r.keys.indexOf(c.me);
  const foe = c.teams[r.keys[1 - my]];
  return (
    <section className="agt-one">
      <h2>{r.winner === my ? "You beat" : "You lost to"} the {foe.label}, {r.wins[my] > r.wins[1 - my] ? `${r.wins[my]}-${r.wins[1 - my]}` : `${r.wins[1 - my]}-${r.wins[my]}`}</h2>
      <p>{ROUNDS[i]}. Best player: <b>{r.mvp.name}</b>, {r.mvp.why}.</p>
      <ol className="drm-games">
        {r.games.map((g, k) => {
          const won = g.score[my] > g.score[1 - my];
          return <li key={k} className={won ? "is-good" : "is-bad"}><small>Game {k + 1}, {g.home === my ? "home" : "away"}</small><b>{g.score[my]}-{g.score[1 - my]}{g.ot ? " OT" : ""}</b><span>{g.hero} scored the winner</span></li>;
        })}
      </ol>
    </section>
  );
}

function Start({ d, send }) {
  const list = d.mine;
  const [me, setMe] = useState(list[0]?.key || "");
  const [mode, setMode] = useState("champions");
  const t = d.mine.find((x) => x.key === me);
  return (
    <section className="agt-ask drm-start">
      <div>
        <h2>Which of your teams was the best ever?</h2>
        <p>Eight teams from your career, each exactly as good as it was that year. Best of seven, one trophy. Your real season does not change.</p>
      </div>
      <div className="drm-pick">
        <label>Your team<select value={me} onChange={(e) => setMe(e.target.value)}>{list.map((x) => <option key={x.key} value={x.key}>{x.label}{x.champion ? " (won the Cup)" : ""}</option>)}</select></label>
        <label>Opponents<select value={mode} onChange={(e) => setMode(e.target.value)}>{Object.entries(d.modes).map(([k, v]) => <option key={k} value={k}>{v}</option>)}</select></label>
        <button type="button" className="gmo-btn gmo-btn--go" disabled={!me} onClick={() => send({ do: "start", me, mode })}>Make the bracket</button>
      </div>
      {t ? <p className="drm-me"><TeamLogoMark team={team(t)} size="table" /><span><b>{nth(t.rank)} best of {d.count + (t.key === "today" ? 1 : 0)} teams</b>{t.record}, {t.pts} points. Stars: {t.stars.map((m) => `${m.name} ${m.ovr}`).join(", ")}</span></p> : null}
    </section>
  );
}

function Friends({ d, send }) {
  const [me, setMe] = useState(d.mine[0]?.key || "");
  const [code, setCode] = useState("");
  const [copied, setCopied] = useState(false);
  const mine = d.mine.find((x) => x.key === me);
  const copy = async () => {
    try { await navigator.clipboard.writeText(mine.code); } catch { const b = document.getElementById("drm-code"); b?.select(); document.execCommand?.("copy"); }
    setCopied(true);
  };
  return (
    <section className="agt-one">
      <h2>Play against a friend</h2>
      <div className="drm-two">
        <div>
          <h3>1. Send your team</h3>
          <p>Your friend pastes the code into their game and plays against your team.</p>
          <label>Team to send<select value={me} onChange={(e) => { setMe(e.target.value); setCopied(false); }}>{d.mine.map((x) => <option key={x.key} value={x.key}>{x.label}</option>)}</select></label>
          <textarea id="drm-code" readOnly rows={3} value={mine?.code || ""} aria-label="Your team code" onFocus={(e) => e.target.select()} />
          <button type="button" className="gmo-btn gmo-btn--go" disabled={!mine} onClick={copy}>{copied ? "Copied" : "Copy the code"}</button>
        </div>
        <div>
          <h3>2. Add their team</h3>
          <p>Paste the code your friend sent you. Their team always gets a place in your next bracket.</p>
          <textarea rows={3} value={code} aria-label="Your friend's code" placeholder="Paste the code here" onChange={(e) => setCode(e.target.value)} />
          <button type="button" className="gmo-btn gmo-btn--go" disabled={!code.trim()} onClick={async () => { if (await send({ do: "add", code })) setCode(""); }}>Add their team</button>
          {d.friends.length ? <ul className="drm-won">{d.friends.map((t) => <li key={t.key}><span><b>{t.label}</b>Would rank {nth(t.rank)} in your career</span><button type="button" className="gmo-btn" onClick={() => send({ do: "drop", key: t.key })}>Remove</button></li>)}</ul> : null}
        </div>
      </div>
    </section>
  );
}

function Next({ c, send, busy }) {
  if (c.done) {
    const t = c.teams[c.alive[0]];
    return (
      <section className={`agt-ask drm-next${t.key === c.me ? " is-won" : ""}`}>
        <TeamLogoMark team={team(t)} size="large" />
        <div><h2>{t.key === c.me ? "You win the Dream Cup!" : `The ${t.label} win the Dream Cup`}</h2><p>{t.record}, {t.pts} points in their season. {t.stars.map((m) => m.name).join(", ")}.</p></div>
        <button type="button" className="gmo-btn gmo-btn--go" onClick={() => send({ do: "quit" })}>New Dream Cup</button>
      </section>
    );
  }
  const foe = c.next && c.teams[c.next.foe];
  return (
    <section className="agt-ask drm-next">
      {foe ? <strong className="drm-chance">{c.next.chance}%<small>to win</small></strong> : null}
      <div>
        <h2>{foe ? `Your next series: the ${foe.label}` : "Your team is out"}</h2>
        {foe && c.guests.length ? (
          <label>Borrow one player from another of your teams, for this series only
            <select value={c.guest} disabled={busy} onChange={(e) => send({ do: "guest", key: e.target.value })}>
              <option value="">Nobody ({c.next.plain}%)</option>
              {c.guests.map((g) => <option key={g.key} value={g.key}>{g.name}, {g.pos}, {g.ovr} overall, {g.from} ({g.chance}%)</option>)}
            </select>
          </label>
        ) : <p>{foe ? `${foe.record}, ${foe.pts} points. ${foe.stars.map((m) => `${m.name} ${m.ovr}`).join(", ")}.` : "Play on to see who wins it."}</p>}
      </div>
      <button type="button" className="gmo-btn gmo-btn--go" disabled={busy} onClick={() => send({ do: "play" })}>Play the {ROUNDS[c.rounds.length].toLowerCase()}</button>
    </section>
  );
}

export default function DreamCupDesk({ data, act, reload }) {
  const d = data.dream;
  const [busy, setBusy] = useState(false);
  const send = async (body) => {
    setBusy(true);
    try { const r = await act({ action: "dream", ...body }); if (r?.ok) await reload(); return Boolean(r?.ok); } finally { setBusy(false); }
  };
  if (!d.on) return <div className="agt drm"><section className="agt-ask"><div><h2>The Dream Cup opens after your first season</h2><p>{d.need}</p></div></section></div>;
  const c = d.cup;
  return (
    <div className="agt drm">
      {c ? <Next c={c} send={send} busy={busy} /> : <Start d={d} send={send} />}
      {c ? <section className="agt-one"><h2>{c.done ? "The bracket" : "Who wins it all?"}</h2><Bracket c={c} /></section> : null}
      {c ? <Series c={c} /> : null}
      {c && !c.done ? <button type="button" className="gmo-btn drm-quit" disabled={busy} onClick={() => send({ do: "quit" })}>Stop this Dream Cup</button> : null}
      {!c ? (
        <section className="agt-one">
          <h2>The best teams of your career</h2>
          {d.now ? <p>Your team today would rank <b>{nth(d.now.rank)} of {d.now.of}</b>.</p> : null}
          <ol className="drm-top">
            {d.top.map((t) => (
              <li key={t.key} className={t.mine ? "is-mine" : ""}>
                <strong>{t.rank}</strong><TeamLogoMark team={team(t)} size="table" />
                <span><b>{t.label}</b>{t.stars.map((m) => m.name).join(", ")}</span>
                <span className="drm-rec"><b>{t.record}</b>{t.titles ? `${t.titles} Dream Cup${t.titles > 1 ? "s" : ""}` : t.champion ? "Won the Cup" : `${t.pts} points`}</span>
              </li>
            ))}
          </ol>
        </section>
      ) : null}
      {!c ? <Friends d={d} send={send} /> : null}
      {!c && d.won.length ? (
        <section className="agt-one"><h2>Your last Dream Cups</h2><ul className="drm-won">{d.won.map((w, i) => <li key={i} className={w.mine ? "is-mine" : ""}><b>{w.label}</b>{w.mine ? "You won it" : `You played the ${w.me}`}</li>)}</ul></section>
      ) : null}
    </div>
  );
}
