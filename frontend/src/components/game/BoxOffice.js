import React, { useEffect, useState } from "react";
import PlayerHeadshot from "../PlayerHeadshot";
import { ensurePlayerHeadshotFields } from "../../utils/playerHeadshots";

/* GM Office, "Box office": ticket price and special nights (backend: services/box_office.py). */

const money = (v) => `${v < 0 ? "-" : "+"}$${Math.abs(v).toFixed(1)}M`;
const small = (v) => `${v < 0 ? "-" : "+"}$${Math.abs(v) >= 1 ? `${Math.abs(v).toFixed(1)}M` : `${Math.round(Math.abs(v) * 1000)}K`}`;
const COLS = 50;
const ROWS = 7;
// People arrive in the same scattered order every time, so the stand fills and empties seat by seat.
const ORDER = Array.from({ length: COLS * ROWS }, (_, i) => ((i * 197 + 61) % (COLS * ROWS)) / (COLS * ROWS));
const COATS = ["#d3221a", "#3b5bff", "#ffcf1f", "#fff", "#2fbf5b"];

function Stand({ fill, white }) {
  return (
    <svg className="box-stand" viewBox={`0 0 ${COLS * 10} ${ROWS * 12}`} role="img" aria-label={`${fill} percent of the seats are taken`}>
      {ORDER.map((o, i) => {
        const x = (i % COLS) * 10;
        const y = Math.floor(i / COLS) * 12;
        const on = o * 100 < fill;
        return on
          ? <g key={i}><rect x={x + 3} y={y + 1} width="4" height="4" fill={i % 3 ? "#f0c49b" : "#8a5a3b"} /><rect x={x + 1} y={y + 5} width="8" height="6" fill={white ? "#fff" : COATS[Math.floor(o * 9973) % 5]} /></g>
          : <rect key={i} x={x + 1} y={y + 6} width="8" height="5" fill="#3a3560" />;
      })}
    </svg>
  );
}

const mood = (v) => (v >= 0.3 ? "Fans get happier" : v <= -0.3 ? "Fans get angrier" : "Fans stay the same");

export default function BoxOffice({ data, act, reload }) {
  const b = data.box;
  const [price, setPrice] = useState(b.price);
  const [day, setDay] = useState(null);
  const [star, setStar] = useState("");
  useEffect(() => { setPrice(b.price); }, [b.price]);
  if (!b.open) return <div className="agt box"><section className="agt-one"><h2>The box office is closed</h2><p>It opens in the preseason, when the schedule is out.</p></section></div>;
  const at = b.steps.find((x) => x.price === price) || b.steps[0];
  const send = async (body) => { const r = await act({ action: "box", ...body }); if (r?.ok) reload(); return r; };
  const g = b.games.find((x) => x.day === day) || b.games.find((x) => !x.booked && x.kinds.some((k) => !k.no)) || b.games[0];
  const pick = b.stars.find((p) => p.id === star) || b.stars[0];
  const changed = price !== b.price;
  return (
    <div className="agt box">
      <section className="agt-one box-price">
        <Stand fill={at.fill} />
        <div className="box-set">
          <div>
            <small>Average ticket</small>
            <strong>${price}</strong>
          </div>
          <input type="range" min={b.steps[0].price} max={b.steps[b.steps.length - 1].price} step={5} value={price} aria-label="Average ticket price" onChange={(e) => setPrice(Number(e.target.value))} />
          <button type="button" className="gmo-btn gmo-btn--go" disabled={!changed} onClick={() => send({ do: "price", price })}>{changed ? `Charge $${price}` : "This is your price"}</button>
        </div>
        <ul className="box-nums">
          <li><b>{at.fill}%</b>of {b.seats.toLocaleString("en-US")} seats filled</li>
          <li><b>${at.gate.toFixed(1)}M</b>a night</li>
          <li className={at.extra >= 0 ? "is-good" : "is-bad"}><b>{money(at.extra)}</b>rest of the season, against the usual ${b.fair}</li>
          <li className={at.mood >= 0.3 ? "is-good" : at.mood <= -0.3 ? "is-bad" : ""}><b>{at.mood > 0 ? "+" : ""}{at.mood.toFixed(1)}</b>{mood(at.mood)} each week. They are at {b.fans}</li>
        </ul>
        <p>One extra dollar in three goes to your building fund. Happy fans make home ice stronger.</p>
      </section>

      <section className="agt-one box-nights">
        <header>
          <h2>Special nights</h2>
          <b>{b.nights_left} of {b.max} left</b>
        </header>
        {g ? (
          <div className="box-plan">
            <ul className="box-games">
              {b.games.map((x) => (
                <li key={x.day}>
                  <button type="button" aria-pressed={x === g} className={`${x === g ? "is-on" : ""}${x.booked ? " is-booked" : ""}`} onClick={() => setDay(x.day)}>
                    <span><b>{x.foe}</b>{x.booked ? x.booked.name : x.date}</span>
                    <strong>{x.booked ? x.booked.fill : x.fill}%</strong>
                  </button>
                </li>
              ))}
            </ul>
            <div>
              <h3>{g.foe}, {g.date}</h3>
              <p>{g.draw} comes to town. {g.booked ? "" : `Without a special night the building is ${g.fill}% full.`}</p>
              {g.booked ? (
                <div className="box-booked">
                  <h4>{g.booked.name}{g.booked.who ? `: ${g.booked.who}` : ""}</h4>
                  <p>The building will be {g.booked.fill}% full.</p>
                  <button type="button" className="gmo-btn" onClick={() => send({ do: "cancel", day: g.day })}>Cancel it</button>
                </div>
              ) : (
                <ul className="box-kinds">
                  {g.kinds.map((k) => (
                    <li key={k.kind} className={k.no ? "is-off" : ""}>
                      <h4>{k.name}</h4>
                      <p>{k.line}</p>
                      {k.kind === "star" && pick ? (
                        <label className="box-star">
                          <span className="fd-face"><PlayerHeadshot player={ensurePlayerHeadshotFields({ player_id: pick.id, name: pick.name, position: pick.pos, ...(pick.face || {}) })} size="md" flag={null} number={null} showFlag={false} /></span>
                          <select value={pick.id} onChange={(e) => setStar(e.target.value)} aria-label="Player on the bobblehead">{b.stars.map((p) => <option key={p.id} value={p.id}>{p.name}, {p.ovr}</option>)}</select>
                        </label>
                      ) : null}
                      <div className="box-get">
                        <span><b>{k.fill}%</b>full</span>
                        <span className={k.extra >= 0 ? "is-good" : "is-bad"}><b>{small(k.extra)}</b>after costs</span>
                        <span className="is-good"><b>+{k.fans}</b>fans</span>
                      </div>
                      <button type="button" className="gmo-btn gmo-btn--go" disabled={Boolean(k.no)} onClick={() => send({ do: "book", day: g.day, kind: k.kind, player_id: k.kind === "star" ? pick?.id : "" })}>{k.no || "Book it"}</button>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          </div>
        ) : <p>No home games left this season.</p>}
      </section>

      <section className="agt-one agt-cols">
        <div>
          <h3>Your season so far</h3>
          <ul className="box-sum">
            <li><span>Average crowd</span><b>{b.full == null ? "No games yet" : `${b.full}% full`}</b></li>
            <li><span>Sold out</span><b>{b.sold_out} of {b.played}</b></li>
            <li><span>Extra money</span><b>{money(b.extra)}</b></li>
            <li><span>Into your building fund</span><b>{money(b.fund)}</b></li>
          </ul>
        </div>
        {b.log.length ? <div><h3>Nights you held</h3><ul className="box-sum">{b.log.map((x) => <li key={x.day}><span>{x.name}{x.who ? `, ${x.who}` : ""}<small>{x.foe}, {x.date}</small></span><b>{x.fill}% full</b></li>)}</ul></div> : null}
        {b.against.length ? <div><h3>Loud nights against you</h3><ul className="box-sum">{b.against.map((x) => <li key={x.date}><span>At the {x.club}</span><b>{x.date}</b></li>)}</ul></div> : null}
      </section>
    </div>
  );
}
