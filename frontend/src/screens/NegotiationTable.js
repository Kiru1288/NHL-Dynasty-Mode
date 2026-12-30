import React, { useCallback, useEffect, useState } from "react";
import { api } from "../services/api";
import { setCbaStance, cbaAction, signTvDeal } from "../services/franchiseService";
import { useGameUI } from "../game/GameUIContext";
import { SCREENS } from "../game/constants";
import { Tabs, money } from "../components/kit";
import OfficeButton from "../components/desks/OfficeButton";
import "./NegotiationTable.css";

const STANCES = [["owners", "Hold the owners' line"], ["middle", "Meet halfway"], ["players", "Side with the players"]];
const span = (y) => (y ? `${y}-${String(Number(y) + 1).slice(-2)}` : "");
const seasons = (n) => `${n} season${Number(n) === 1 ? "" : "s"}`;
const signed = (n) => `${Number(n) > 0 ? "+" : ""}${n}`;

export function term(value, unit) {
  if (value == null) return "–";
  const n = Number(value);
  if (unit === "$K") return n ? `+$${Math.round(n)}K` : "No raise";
  if (unit === "yrs") return `${Number(n.toFixed(1))} years`;
  if (unit === "pts") return n ? `${n > 0 ? "+" : ""}${n.toFixed(1)} pts` : "No change";
  return `${n.toFixed(1)}%`;
}

const firstTab = (d) => {
  if (d.cba?.status === "lockout") return "cba";
  if (d.local?.open) return "local";
  if (d.national?.open) return "national";
  return d.cba?.status === "talks" ? "cba" : "local";
};

/** Where TV money and the league's labour deal are bargained. */
export default function NegotiationTable() {
  const { setScreen } = useGameUI();
  const [data, setData] = useState(null);
  const [tab, setTab] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  const load = useCallback(async () => {
    const { data: d } = await api.get("/api/franchise/negotiations");
    setData(d);
    setTab((t) => t || firstTab(d));
  }, []);
  useEffect(() => { load().catch(() => setError("The table did not load.")); }, [load]);

  const run = async (fn) => {
    if (busy) return;
    setBusy(true);
    setError("");
    try {
      await fn();
    } catch (e) {
      const why = e?.response?.data?.detail;
      setError(typeof why === "string" ? why : "That did not go through. Try again.");
    } finally {
      setBusy(false);
    }
  };
  const local = (body) => run(async () => {
    const { data: d } = await api.post("/api/franchise/negotiations/local-tv", body);
    setData((v) => ({ ...v, local: d.local }));
  });
  const cba = (fn) => run(async () => {
    const d = await fn();
    setData((v) => ({ ...v, cba: d }));
  });

  const tabs = [
    ["local", `Local TV${data?.local?.open ? " (open)" : ""}`],
    ["national", `National TV${data?.national?.open ? " (vote)" : ""}`],
    ["cba", `CBA${data?.cba?.status === "talks" ? " (talks)" : data?.cba?.status === "lockout" ? " (lockout)" : ""}`],
  ];
  return (
    <main className="nt dk">
      <header className="nt-top">
        <button type="button" className="dk-btn" onClick={() => setScreen(SCREENS.HUB)}>Back</button>
        <h1>The Negotiation Table</h1>
        <Tabs items={tabs} value={tab} onChange={setTab} label="Negotiations" />
        <OfficeButton tabs={["naming", "agents"]}>Arena name</OfficeButton>
      </header>
      {error ? <p className="nt-error" role="alert">{error}</p> : null}
      <div className="nt-body">
        {!data ? (error ? null : <p className="dk-none">Setting the table</p>)
          : tab === "national" ? <National tv={data.national} busy={busy} onVote={(key) => run(async () => { await signTvDeal(key); await load(); })} />
            : tab === "cba" ? <Labour cba={data.cba} busy={busy} act={cba} />
              : <Local tv={data.local} busy={busy} act={local} />}
      </div>
    </main>
  );
}

function Local({ tv, busy, act }) {
  if (!tv.open) {
    return (
      <section className="nt-card nt-quiet">
        <h2>{tv.current ? `${tv.current.name} has your games` : tv.covered_until ? "Your games are covered" : "No local deal"}</h2>
        {tv.current ? <p className="nt-big">{money(tv.current.fee)} a season</p> : null}
        <p>{tv.covered_until ? `The deal runs through ${span(tv.covered_until - 1)}.` : "No broadcaster carries your games right now."} {tv.can_open ? "Broadcasters will talk to you now." : "Talks open in its last season."}</p>
        {tv.can_open ? <button type="button" className="dk-btn is-go" disabled={busy} onClick={() => act({ action: "open" })}>{tv.covered_until ? "Start early talks" : "Call the broadcasters"}</button> : null}
        <Past rows={tv.history} />
      </section>
    );
  }
  return (
    <>
      <section className="nt-brief">
        <p><b>{tv.days_left} days left.</b> {tv.starts > tv.season ? "If nobody signs, talks close until the current deal runs out." : "If nobody signs, the club takes a cheap one-season stopgap."}</p>
        <p>A club like yours usually gets about <b>{money(tv.fair)}</b> a season. The deal starts in {span(tv.starts)}.</p>
      </section>
      <div className="nt-bidders">
        {tv.bidders.map((b) => <Bidder key={`${b.id}-${b.fee}-${b.term}`} b={b} busy={busy} act={act} bonus={b.bonus ? tv.bonus_table : null} />)}
      </div>
      {tv.log?.length ? (
        <section className="nt-card nt-log">
          <h2>What was said</h2>
          <ol>{tv.log.map((l, i) => <li key={i}><b>{l.who}</b> {l.text}</li>)}</ol>
        </section>
      ) : null}
    </>
  );
}

function Bidder({ b, busy, act, bonus }) {
  const [fee, setFee] = useState(() => (Number(b.fee) * 1.15).toFixed(2));
  const [years, setYears] = useState(b.term);
  const gone = b.status !== "open";
  return (
    <article className={`nt-bidder ${gone ? "is-gone" : ""}`}>
      <header><h2>{b.name}</h2><small>{b.kind}</small></header>
      <p className="nt-big">{money(b.fee)}<small> a season, {seasons(b.term)}</small></p>
      <p className="nt-said">“{b.said}”</p>
      <ul className="nt-facts">
        <li><span>Fans</span><b className={b.fans > 0 ? "is-up" : b.fans < 0 ? "is-down" : ""}>{b.fans ? signed(b.fans) : "No change"}</b></li>
        <li><span>Patience</span><b>{gone ? "Left the table" : `${b.patience} more ${b.patience === 1 ? "push" : "pushes"}`}</b></li>
        {bonus ? bonus.map(([label, m]) => <li key={label}><span>{label}</span><b>+{money(m, 1)}</b></li>) : null}
      </ul>
      {gone ? null : (
        <>
          <form className="nt-ask" onSubmit={(e) => { e.preventDefault(); act({ action: "counter", bidder: b.id, fee: Number(fee), term: Number(years) }); }}>
            <label>Ask for ($M)<input type="number" min="0.1" step="0.05" value={fee} onChange={(e) => setFee(e.target.value)} /></label>
            {b.bonus ? null : <label>Seasons<select value={years} onChange={(e) => setYears(Number(e.target.value))}>{[1, 2, 3, 4, 5].map((n) => <option key={n} value={n}>{n}</option>)}</select></label>}
            <button type="submit" className="dk-btn" disabled={busy || !(Number(fee) > 0)}>Counter</button>
          </form>
          <button type="button" className="dk-btn" disabled={busy || b.squeezed} onClick={() => act({ action: "squeeze", bidder: b.id })}>{b.squeezed ? "Rival bid already shown" : "Show them a better bid"}</button>
          <button type="button" className="dk-btn is-go" disabled={busy} onClick={() => act({ action: "sign", bidder: b.id })}>Sign at {money(b.fee)}</button>
        </>
      )}
    </article>
  );
}

function Past({ rows }) {
  if (!rows?.length) return null;
  return (
    <table className="nt-past">
      <caption>Your local deals</caption>
      <tbody>{[...rows].reverse().map((d) => <tr key={`${d.name}-${d.from}`}><th scope="row">{d.name}</th><td>{span(d.from)}, {seasons(d.term)}</td><td>{money(d.fee)}</td></tr>)}</tbody>
    </table>
  );
}

const pct = (v) => `${(Number(v || 0) * 100).toFixed(1)}%`;

function National({ tv, busy, onVote }) {
  const last = Number(tv.current?.start_year || 0) + Number(tv.current?.term || 10) - 1;
  return (
    <>
      <section className="nt-brief">
        <p><b>{tv.current?.label}</b> {tv.open ? "is in its last season. Your vote picks the next one." : `runs through ${span(last)}. The next vote is that season.`}</p>
        <p>The national deal feeds every club and drives how fast the salary cap grows.</p>
      </section>
      <div className="nt-bidders">
        {(tv.options || []).map((o) => (
          <article key={o.key} className="nt-bidder">
            <header><h2>{o.label}</h2><small>10 seasons</small></header>
            <p className="nt-said">{o.blurb}</p>
            <ul className="nt-facts">
              <li><span>Cap jump in year one</span><b className={o.signing_bump > 0 ? "is-up" : ""}>+{pct(o.signing_bump)}</b></li>
              <li><span>Cap growth every year</span><b className="is-up">+{pct(o.escalator)}</b></li>
              <li><span>Typical yearly swing</span><b>±{pct(o.volatility)}</b></li>
              <li><span>Small-market drag</span><b className={o.small_market < 0 ? "is-down" : ""}>{o.small_market ? pct(o.small_market) : "None"}</b></li>
            </ul>
            {tv.open ? <button type="button" className="dk-btn is-go" disabled={busy} onClick={() => onVote(o.key)}>Vote for this deal</button> : null}
          </article>
        ))}
      </div>
    </>
  );
}

function Labour({ cba, busy, act }) {
  const talks = cba.talks;
  const [sure, setSure] = useState("");
  const live = Boolean(talks);
  const last = cba.history?.[cba.history.length - 1];
  return (
    <>
      <section className={`nt-brief ${cba.status === "lockout" ? "is-hot" : ""}`}>
        {live ? (
          <>
            <p><b>{cba.status === "lockout" ? `Lockout, day ${cba.lockout?.days || 0}. ${cba.lockout?.games_cancelled || 0} games lost.` : `The agreement expires on September 15, ${cba.term?.[1]}.`}</b> {talks.headline}</p>
            <div className="nt-meters">
              <Meter label="Close to a deal" value={talks.progress} />
              <Meter label="Union anger" value={talks.union_mood} hot />
            </div>
          </>
        ) : (
          <p><b>Labour peace through September 15, {cba.term?.[1]}.</b> Talks open in January of the last season. Your stance on each issue is asked then.{last?.games_cancelled ? ` The last deal cost ${last.games_cancelled} games.` : ""}</p>
        )}
      </section>
      <div className="nt-issues">
        {(cba.issues || []).map((i) => (
          <article key={i.key} className="nt-issue">
            <div><h2>{i.label}</h2><p>{i.why}</p></div>
            {live ? <Rope i={i} /> : <p className="nt-big">{term(i.current, i.unit)}</p>}
            {live ? (
              <div className="nt-stance" role="radiogroup" aria-label={`Your stance on ${i.label}`}>
                {STANCES.map(([id, label]) => <button key={id} type="button" role="radio" aria-checked={i.stance === id} disabled={busy} onClick={() => act(() => setCbaStance(i.key, id))}>{label}</button>)}
              </div>
            ) : null}
          </article>
        ))}
      </div>
      {live ? (
        <section className="nt-levers">
          <button type="button" className={`dk-btn ${sure === "final" ? "is-stop" : ""}`} disabled={busy || talks.final_offer_used} onClick={() => (sure === "final" ? act(() => cbaAction("final_offer")) : setSure("final"))}>{talks.final_offer_used ? "Final offer already made" : sure === "final" ? "Yes, make the final offer" : "Make a final offer"}</button>
          <button type="button" className={`dk-btn ${sure === "cave" ? "is-stop" : ""}`} disabled={busy} onClick={() => (sure === "cave" ? act(() => cbaAction("accept_union")) : setSure("cave"))}>{sure === "cave" ? "Yes, take the union's terms" : "Take the union's terms"}</button>
          <p>A hard line gets better terms for owners but slows the talks. With no deal by the new season, games are cancelled. A refused final offer makes the union angrier.</p>
        </section>
      ) : null}
      {talks?.log?.length ? <section className="nt-card nt-log"><h2>Round by round</h2><ol>{[...talks.log].reverse().slice(0, 8).map((l, i) => <li key={i}>{l.text}</li>)}</ol></section> : null}
    </>
  );
}

function Meter({ label, value, hot }) {
  const v = Math.round(Math.max(0, Math.min(100, Number(value) || 0)));
  return <div className={`nt-meter ${hot ? "is-hot" : ""}`}><span>{label}</span><i><em style={{ width: `${v}%` }} /></i><b>{v}</b></div>;
}

/** Both sides on one line, from the owners' opening position to the union's. */
function Rope({ i }) {
  const width = Number(i.union_open) - Number(i.owner_open) || 1;
  const at = (v) => Math.max(0, Math.min(100, ((Number(v) - Number(i.owner_open)) / width) * 100));
  return (
    <div className="nt-rope">
      <div className="nt-rope__line"><i style={{ left: `${at(i.owner)}%` }} className="is-owner" /><i style={{ left: `${at(i.union)}%` }} className="is-union" /><i style={{ left: `${at(i.current)}%` }} className="is-now" /></div>
      <p><b className="is-owner">Owners {term(i.owner, i.unit)}</b><span>Today {term(i.current, i.unit)}</span><b className="is-union">Players {term(i.union, i.unit)}</b></p>
    </div>
  );
}
