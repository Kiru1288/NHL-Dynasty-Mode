import React, { useRef, useState } from "react";
import PlayerHeadshot from "../PlayerHeadshot";
import { ensurePlayerHeadshotFields } from "../../utils/playerHeadshots";

/* GM Office, "Was I right?": every big decision, judged by what the players did afterwards (backend: services/hindsight.py). */

const WORD = { right: "Right", wrong: "Wrong", even: "Even", soon: "Too early" };
const FILTERS = [["", "All"], ["refused", "Trades you refused"], ["trade", "Trades you made"], ["draft", "Draft picks"], ["gone", "Players who left"]];
const when = (iso) => { const d = new Date(`${iso}T12:00:00`); return Number.isNaN(d.getTime()) ? "" : d.toLocaleDateString("en-US", { month: "short", day: "numeric", year: "numeric" }); };

function Row({ r }) {
  if (r.label) return <li className="hnd-row"><span className="hnd-pick">Pick</span><div><b>{r.label}</b><p>Not used yet</p></div></li>;
  const l = r.line || {};
  const goalie = r.pos === "G";
  const diff = r.now != null && r.then ? r.now - r.then : 0;
  return (
    <li className="hnd-row">
      <span className="fd-face"><PlayerHeadshot player={ensurePlayerHeadshotFields({ player_id: r.id, name: r.name, position: r.pos, age: r.age, ...(r.face || {}) })} size="md" flag={null} number={null} showFlag={false} /></span>
      <div>
        <b>{r.name}</b>
        <p>{r.pos}{r.club ? `, ${r.club}` : ""}. {l.gp ? (goalie ? `${l.w} wins in ${l.gp} games since` : `${l.pts} points in ${l.gp} games since`) : "No NHL games since"}</p>
      </div>
      <strong className={diff > 0 ? "is-up" : diff < 0 ? "is-down" : ""}>{r.now ?? "Out"}<small>{r.now == null ? "of the NHL" : r.then ? `was ${r.then}` : "overall"}</small></strong>
    </li>
  );
}

const ROAD = { trade: "What if you had not made this trade?", refused: "What if you had said yes?", gone: "What if he had stayed?" };
const list = (a) => (a.length < 2 ? a.join("") : `${a.slice(0, -1).join(", ")} and ${a[a.length - 1]}`);

function Road({ x, act }) {
  const [r, setR] = useState(null);
  const [busy, setBusy] = useState(false);
  const play = async () => { setBusy(true); const got = await act({ action: "other_road", key: x.key }, { silent: true }); setBusy(false); if (got?.ok) setR(got.result); };
  if (!r) {
    return (
      <div className="hnd-road">
        <h3>{ROAD[x.kind]}</h3>
        <button type="button" className="gmo-btn gmo-btn--go" disabled={busy} onClick={play}>{busy ? "Playing it out" : "Play it out"}</button>
      </div>
    );
  }
  const pts = r.odds ? r.odds.pts : r.place ? r.place.pts : [0, 0];
  const d = pts[1] - pts[0];
  const tone = d > 0 ? "is-good" : d < 0 ? "is-bad" : "";
  const nth = (n) => `${n}${[, "st", "nd", "rd"][n % 100 > 10 && n % 100 < 14 ? 0 : n % 10] || "th"}`; // eslint-disable-line no-sparse-arrays
  return (
    <div className="hnd-road is-open" aria-live="polite">
      <h3>{ROAD[x.kind]}</h3>
      <h2>{d > 0 ? `${d} more ${d === 1 ? "point" : "points"}${r.past ? " last season" : ""}` : d < 0 ? `${-d} fewer ${d === -1 ? "point" : "points"}${r.past ? " last season" : ""}` : "About the same season"}</h2>
      <ul className="hnd-ways">
        <li className={tone}><span>Points{r.past ? "" : " at the end"}</span><b>{pts[0]}</b><i aria-label="becomes" /><b>{pts[1]}</b></li>
        {r.odds ? <li className={r.odds.in[1] > r.odds.in[0] ? "is-good" : r.odds.in[1] < r.odds.in[0] ? "is-bad" : ""}><span>Playoff chance</span><b>{r.odds.in[0]}%</b><i aria-label="becomes" /><b>{r.odds.in[1]}%</b></li> : null}
        {r.place ? <li className={r.place.rank[1] < r.place.rank[0] ? "is-good" : r.place.rank[1] > r.place.rank[0] ? "is-bad" : ""}><span>{r.place.conf} place</span><b>{nth(r.place.rank[0])}</b><i aria-label="becomes" /><b>{nth(r.place.rank[1])}</b></li> : null}
        {Math.abs(r.cap) >= 0.1 ? <li className={r.cap > 0 ? "is-bad" : "is-good"}><span>Cap space</span><b>{r.cap > 0 ? "-" : "+"}${Math.abs(r.cap).toFixed(1)}M</b></li> : null}
      </ul>
      <p>{[r.come.length ? `${list(r.come)} ${r.come.length > 1 ? "play" : "plays"} for you` : "", r.gone.length ? `${list(r.gone)} ${r.gone.length > 1 ? "do" : "does"} not` : ""].filter(Boolean).join(". ")}.{r.rival && Math.abs(r.rival.points) >= 0.8 ? ` The ${r.rival.name} would have ${Math.round(Math.abs(r.rival.points))} ${r.rival.points > 0 ? "more" : "fewer"} from the same games.` : ""}</p>
      {r.turned.length ? (
        <>
          <h3>{r.turned.length === 1 ? "The game most likely to change" : `The ${r.turned.length} games most likely to change`}</h3>
          <ul className="hnd-turn">{r.turned.map((g) => <li key={g.iso}><span>{when(g.iso)}, {g.home ? "home to" : "at"} the {g.vs}</span><b>{g.us > g.them ? "Won" : "Lost"} {g.us}-{g.them}</b><i aria-label="becomes" /><b className={g.win ? "is-good" : "is-bad"}>{g.win ? "A win" : "A loss"}</b></li>)}</ul>
        </>
      ) : null}
      <p className="ppl-tip">Your {r.games} real games since that day, played again with the other players, as good as they are now.{r.skip.length ? ` Not counted: ${list(r.skip)}.` : ""}</p>
    </div>
  );
}

export default function HindsightDesk({ data, act }) {
  const d = data.hindsight;
  const [kind, setKind] = useState("");
  const [key, setKey] = useState("");
  const one = useRef(null);
  const rows = d.items.filter((x) => !kind || x.kind === kind);
  const x = rows.find((r) => r.key === key) || rows.find((r) => r.verdict === "wrong" || r.verdict === "right") || rows[0];
  const pick = (k) => { setKey(k); if (window.innerWidth <= 860) setTimeout(() => one.current?.scrollIntoView({ block: "start" }), 30); };
  const known = d.right + d.wrong;
  return (
    <div className="agt hnd">
      <section className="agt-ask crc-top">
        <div>
          <h2>{known ? `You were right ${d.right} ${d.right === 1 ? "time" : "times"} out of ${known}` : "Time will tell"}</h2>
          <p>Every big trade, trade offer, early draft pick and lost player, judged by what the players did after you decided.</p>
        </div>
        <dl><div><dt>Right</dt><dd>{d.right}</dd></div><div><dt>Wrong</dt><dd>{d.wrong}</dd></div></dl>
      </section>
      {!d.items.length ? <section className="agt-one"><p>Nothing to look back on yet. Make a trade, turn one down or use a draft pick, and it shows up here.</p></section> : (
        <>
          <div className="hnd-tabs">{FILTERS.filter(([k]) => !k || d.items.some((r) => r.kind === k)).map(([k, l]) => <button type="button" key={k} aria-pressed={kind === k} className={kind === k ? "is-on" : ""} onClick={() => { setKind(k); setKey(""); }}>{l}</button>)}</div>
          <div className="agt-main">
            <nav className="agt-list hnd-list" aria-label="Your decisions">
              {rows.map((r) => (
                <button type="button" key={r.key} aria-pressed={r.key === x.key} className={r.key === x.key ? "is-on" : ""} onClick={() => pick(r.key)}>
                  <strong className={`hnd-v is-${r.verdict}`}>{WORD[r.verdict]}</strong>
                  <span><b>{r.title}</b><em>{when(r.iso)}</em></span>
                </button>
              ))}
            </nav>
            <section className="agt-one" key={x.key} ref={one}>
              <header>
                <div><small>{when(x.iso)}</small><h2>{x.title}</h2><p>{x.line}</p></div>
                <div className={`hnd-big is-${x.verdict}`}><strong>{x.verdict === "right" ? "You were right" : x.verdict === "wrong" ? "You were wrong" : WORD[x.verdict]}</strong></div>
              </header>
              <div className={`hnd-sides${x.sides.length === 1 ? " is-one" : ""}`}>
                {x.sides.map((s, i) => (
                  <div key={s.head} className={x.sides.length > 1 && s.worth > x.sides[1 - i].worth && x.verdict !== "even" && x.verdict !== "soon" ? "is-best" : ""}>
                    <h3>{s.head}</h3>
                    <ul>{s.rows.map((r) => <Row key={r.id} r={r} />)}</ul>
                    {x.sides.length > 1 ? <p className="hnd-sum">Value today <b>{s.worth}</b></p> : null}
                  </div>
                ))}
              </div>
              {ROAD[x.kind] ? <Road x={x} act={act} /> : null}
              {x.sides.length > 1 ? <p className="ppl-tip">Value counts the games and points since that day, how good he is now, and how much a young player can still grow.</p> : null}
            </section>
          </div>
        </>
      )}
    </div>
  );
}
