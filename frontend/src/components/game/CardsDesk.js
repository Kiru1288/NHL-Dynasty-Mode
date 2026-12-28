import React, { useMemo, useState } from "react";
import { TEAM_COLORS } from "../boxscore/BoxScoreArcade";
import { TeamLogoMark } from "../../screens/statsCentral/cells";

/* GM Office, "Hockey cards": packs, a shop and your album (backend: services/hockey_cards.py). */

const $ = (v) => `$${Number(v).toLocaleString("en-US", { minimumFractionDigits: v < 100 ? 2 : 0, maximumFractionDigits: v < 100 ? 2 : 0 })}`;
const TAG = { rookie: "Rookie card", week: "Star of the week" };
const PRINT = { foil: "Foil", signed: "Signed" };

function Card({ c, Face, children }) {
  const [a, b] = TEAM_COLORS[c.team] || ["#2553c7", "#ffd21f"];
  return (
    <article className={`hcd-card is-${c.kind} is-${c.print || "plain"}`} style={{ "--a": a, "--b": b }}>
      <div className="hcd-pic">
        <Face size="lg" p={{ ...c.face, id: c.pid, player_id: c.pid, name: c.name, pos: c.pos }} />
        <strong>{c.ovr}</strong>
        <span className="hcd-club"><TeamLogoMark team={{ abbreviation: c.team, abbr: c.team, name: c.team }} size="table" /></span>
        {c.print === "signed" ? <i aria-hidden="true">{c.name}</i> : null}
      </div>
      <h3>{c.name}</h3>
      <p>{c.pos} · {c.season}-{String(c.season + 1).slice(-2)}</p>
      {c.kind !== "base" || c.print ? <em>{[TAG[c.kind], PRINT[c.print]].filter(Boolean).join(", ")}</em> : null}
      {c.txt ? <small>{c.txt}</small> : null}
      {children}
    </article>);
}

function Opening({ cards, Face, onDone }) {
  const [up, setUp] = useState(() => new Set());
  const all = up.size >= cards.length;
  const turn = (i) => setUp((v) => new Set([...v, i]));
  return (
    <section className="agt-one hcd-open">
      <div className="hcd-bar"><h2>{all ? `${$(cards.reduce((n, c) => n + c.worth, 0))} in this pack` : "Turn them over"}</h2>
        <button type="button" className="gmo-btn gmo-btn--go" onClick={() => (all ? onDone() : setUp(new Set(cards.map((_, i) => i))))}>{all ? "Put them in the album" : "Turn all"}</button></div>
      <div className="hcd-row">{cards.map((c, i) => (up.has(i)
        ? <Card key={c.id} c={c} Face={Face}><footer><b>{$(c.worth)}</b>{c.new ? <span>New</span> : null}</footer></Card>
        : <button key={c.id} type="button" className="hcd-back" onClick={() => turn(i)} aria-label={`Turn over card ${i + 1}`}><span>Card {i + 1}</span></button>))}</div>
    </section>);
}

const SORTS = [["worth", "Worth most"], ["gain", "Biggest gains"], ["new", "Newest"], ["mine", "Your club"], ["rookie", "Rookie cards"]];

export default function CardsDesk({ data, act, reload, Face }) {
  const d = data.cards;
  const [pack, setPack] = useState(null);
  const [sort, setSort] = useState("worth");
  const [n, setN] = useState(18);
  const [sure, setSure] = useState(0);
  const go = async (body) => { const r = await act({ action: "cards", ...body }); if (r?.ok) { if (r.cards) setPack(r.cards); setSure(0); reload(); } };
  const list = useMemo(() => {
    const rows = [...d.cards];
    if (sort === "gain") return rows.filter((c) => c.paid).sort((x, y) => (y.worth - y.paid) - (x.worth - x.paid));
    if (sort === "new") return rows.sort((x, y) => y.id - x.id);
    if (sort === "mine") return rows.filter((c) => c.team === d.mine);
    if (sort === "rookie") return rows.filter((c) => c.kind === "rookie");
    return rows;
  }, [d.cards, d.mine, sort]);
  return (
    <div className="agt hcd">
      <section className="agt-one hcd-top">
        <div><h2>Your album is worth {$(d.total)}</h2>
          <p>{d.count} cards. A card follows the real career: pick the kids who will be stars, and wait.</p></div>
        <dl><div><dt>Pocket money</dt><dd>{$(d.money)}</dd></div></dl>
        {pack ? null : d.packs ? <button type="button" className="gmo-btn gmo-btn--go" onClick={() => go({ do: "open" })}>Open a pack ({d.packs})</button>
          : <button type="button" className="gmo-btn" disabled={d.money < d.pack_price} onClick={() => go({ do: "buy_pack" })}>Buy a pack, {$(d.pack_price)}</button>}
      </section>
      {pack ? <Opening key={pack[0].id} cards={pack} Face={Face} onDone={() => setPack(null)} /> : null}
      <section className="agt-one">
        <h2>In the shop this week</h2>
        <div className="hcd-row is-six">{d.shop.map((c) => (
          <Card key={c.id} c={c} Face={Face}><button type="button" className="gmo-btn" disabled={d.money < c.price} onClick={() => go({ do: "buy", id: c.id })}>Buy, {$(c.price)}</button></Card>))}</div>
      </section>
      <section className="agt-one">
        <h2>This season's goals</h2>
        <p>Only cards from this season count. Each goal pays two free packs.</p>
        <ul className="hcd-goals">{d.goals.map((g) => (
          <li key={g.key} className={g.done ? "is-done" : ""}><b>{g.done ? "Done" : `${g.have} of ${g.need}`}</b><span>{g.text}</span><i style={{ width: `${(g.done ? 1 : g.have / g.need) * 100}%` }} /></li>))}</ul>
      </section>
      <section className="agt-one">
        <div className="hcd-bar"><h2>Your album</h2>
          <div role="group" aria-label="Sort the album">{SORTS.map(([k, t]) => <button key={k} type="button" aria-pressed={sort === k} className={sort === k ? "is-on" : ""} onClick={() => { setSort(k); setN(18); }}>{t}</button>)}</div>
          {d.extra ? <button type="button" className="gmo-btn" onClick={() => go({ do: "sell_extra" })}>Sell {d.extra} double{d.extra === 1 ? "" : "s"}</button> : null}</div>
        {list.length ? <div className="hcd-row is-six">{list.slice(0, n).map((c) => (
          <Card key={c.id} c={c} Face={Face}>
            <footer><b>{$(c.worth)}</b>{c.paid ? <span className={c.worth >= c.paid ? "is-up" : "is-down"}>paid {$(c.paid)}</span> : c.copies > 1 ? <span>You have {c.copies}</span> : null}</footer>
            <button type="button" className="hcd-sell" onClick={() => (sure === c.id ? go({ do: "sell", id: c.id }) : setSure(c.id))}>{sure === c.id ? `Yes, sell for ${$(c.worth * d.sell)}` : "Sell"}</button>
          </Card>))}</div> : <p>{d.count ? "No cards here yet." : "Empty. Open your first pack."}</p>}
        {list.length > n ? <button type="button" className="gmo-btn hcd-more" onClick={() => setN(n + 30)}>Show more ({list.length - n})</button> : null}
      </section>
    </div>
  );
}
