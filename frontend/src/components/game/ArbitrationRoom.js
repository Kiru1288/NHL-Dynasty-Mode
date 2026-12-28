import React, { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import PlayerHeadshot from "../PlayerHeadshot";
import { ensurePlayerHeadshotFields } from "../../utils/playerHeadshots";
import { arbitrationAction, getArbitrationRoom } from "../../services/franchiseService";

/* The arbitration hearing (backend: services/arbitration_room.py): your number, two comparable players, two points about him. */

const money = (v) => `$${Number(v).toFixed(2)}M`;
const yrs = (n) => `${n} year${n === 1 ? "" : "s"}`;
const MOOD = ["He will be fine with it", "He will not like it", "He will be hurt", "He will be very hurt"];
const LEFT = ["He left on good terms.", "He did not like it. He will remember it for three years.", "He is hurt. He will remember it for three years.", "He is very hurt. He will remember it for three years."];
const mood = (h) => (h <= 0 ? 0 : h <= 2 ? 1 : h <= 5 ? 2 : 3);

export default function ArbitrationRoom({ playerId, onClose, onDone }) {
  const [d, setD] = useState(null);
  const [num, setNum] = useState("fair");
  const [comps, setComps] = useState([]);
  const [points, setPoints] = useState([]);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const fresh = useRef(null); // the contract screens repaint from this when the hearing closes

  useEffect(() => {
    let live = true;
    getArbitrationRoom(playerId).then((r) => { if (live) setD(r.room); }).catch((e) => { if (live) setErr(String(e?.response?.data?.message || e?.message || "That did not work.")); });
    return () => { live = false; };
  }, [playerId]);

  useEffect(() => {
    const esc = (e) => { if (e.key === "Escape") { e.stopPropagation(); onClose(fresh.current); } };
    window.addEventListener("keydown", esc, true);
    return () => window.removeEventListener("keydown", esc, true);
  }, [onClose]);

  const send = async (body) => {
    setBusy(true);
    setErr("");
    try {
      const data = await arbitrationAction({ player_id: playerId, ...body });
      if (!data?.ok) { setErr(data?.reason || "That did not work."); return; }
      fresh.current = data;
      if (data.room?.done) onDone(data);
      else setD(data.room);
    } catch (e) {
      setErr(String(e?.response?.data?.message || e?.message || "That did not work."));
    } finally {
      setBusy(false);
    }
  };
  const flip = (list, set, id) => set(list.includes(id) ? list.filter((x) => x !== id) : [...list, id].slice(-2));

  const p = d?.player;
  const r = d?.result;
  const hurt = d ? d.points.filter((x) => points.includes(x.key)).reduce((a, x) => a + x.hurt, 0) : 0;
  const club = d?.numbers.find((n) => n.key === num)?.m;

  return createPortal(
    <div className="chp arb" role="dialog" aria-modal="true" aria-label="Arbitration hearing">
      <header><h1>{r ? "The ruling" : "Arbitration hearing"}</h1><button type="button" onClick={() => onClose(fresh.current)}>{r ? "Decide later" : "Not now"}</button></header>
      {err ? <p className="fd-err">{err}</p> : null}
      {!d ? <p className="arb-wait">{err ? "" : "Opening the hearing…"}</p> : (
        <div className="arb-body">
          <section className="arb-top">
            <span className="fd-face"><PlayerHeadshot player={ensurePlayerHeadshotFields({ player_id: p.id, name: p.name, position: p.pos, age: p.age, ...(p.face || {}) })} size="md" flag={null} number={null} showFlag={false} /></span>
            <div>
              <h2>{p.name}</h2>
              <p>{p.pos}, {p.age}, overall {p.ovr}. Made {money(d.last_pay)}.</p>
            </div>
            <div className="arb-big">
              {r ? <><strong>{money(r.award)}</strong><span>for {yrs(r.years)}</span></> : <><strong>{money(d.ask)}</strong><span>is what he wants, for {yrs(d.years)}</span></>}
            </div>
          </section>

          {r ? (
            <>
              <div className="arb-line" aria-hidden="true">
                <i style={{ left: `${Math.max(0, Math.min(100, (100 * (r.award - r.club)) / Math.max(0.01, r.ask - r.club)))}%` }} />
              </div>
              <p className="arb-ends"><span>You said {money(r.club)}</span><span>He said {money(r.ask)}</span></p>
              <div className="arb-two">
                <section>
                  <h2>Your case</h2>
                  <ul>{r.heard.map((h) => <li key={h.text} className={h.good ? "is-good" : "is-bad"}><b>{h.text}</b>{h.take}</li>)}</ul>
                </section>
                <section>
                  <h2>His agent's case</h2>
                  <ul>{r.agent.length ? r.agent.map((h) => <li key={h}><b>{h}.</b></li>) : <li>He had little to say.</li>}</ul>
                  <p className="arb-mood">{LEFT[mood(r.hurt)]}</p>
                </section>
              </div>
            </>
          ) : (
            <>
              <section>
                <h2>1. Your number</h2>
                <div className="arb-nums">
                  {d.numbers.map((n) => (
                    <button key={n.key} type="button" className={num === n.key ? "is-on" : ""} aria-pressed={num === n.key} onClick={() => setNum(n.key)}><strong>{money(n.m)}</strong>{n.name}</button>
                  ))}
                </div>
                <p>The ruling lands between your number and his. Go too low and the arbitrator stops listening.</p>
              </section>
              <section>
                <h2>2. Two players like him <small>{comps.length} of 2</small></h2>
                <p>Same age, same level, less money. A bad match is thrown out and costs you.</p>
                <ul className="arb-comps">
                  {d.comps.map((c) => (
                    <li key={c.id}>
                      <button type="button" className={comps.includes(c.id) ? "is-on" : ""} aria-pressed={comps.includes(c.id)} onClick={() => flip(comps, setComps, c.id)}>
                        <strong>{money(c.pay)}</strong>
                        <span><b>{c.name}, {c.team}</b>{c.line}</span>
                        <span className="arb-fit"><b>{c.ovr}</b>overall</span>
                        <span className="arb-fit"><b>{c.age}</b>years old</span>
                      </button>
                    </li>
                  ))}
                </ul>
              </section>
              <section>
                <h2>3. What you say about him <small>{points.length} of 2</small></h2>
                <p>He is in the room. Say what the facts support.</p>
                <ul className="arb-points">
                  {d.points.map((x) => (
                    <li key={x.key}>
                      <button type="button" className={points.includes(x.key) ? "is-on" : ""} aria-pressed={points.includes(x.key)} onClick={() => flip(points, setPoints, x.key)}>
                        <b>{x.title}</b><span>{x.fact}</span>
                        <em className={x.hurt >= 3 ? "is-bad" : ""}>{x.hurt === 0 ? "No hard feelings" : x.hurt <= 2 ? "Stings" : "Hurts him"}</em>
                      </button>
                    </li>
                  ))}
                </ul>
              </section>
            </>
          )}
        </div>
      )}
      {d ? (
        <footer>
          {r ? (
            <>
              <p>{r.can_walk ? "Too much? Walk away and he is a free agent." : r.award < r.limit ? `Awards under ${money(r.limit)} are final.` : "You took him here, so the award is final."}</p>
              {r.can_walk ? <button type="button" disabled={busy} onClick={() => send({ do: "walk" })}>Walk away</button> : null}
              <button type="button" className="is-main" disabled={busy} onClick={() => send({ do: "pay" })}>Pay {money(r.award)}</button>
            </>
          ) : (
            <>
              <p>You say <b>{money(club)}</b>, he says <b>{money(d.ask)}</b>. {MOOD[mood(hurt)]}.</p>
              <button type="button" disabled={busy} onClick={() => send({ do: "settle" })}>Settle at {money(d.settle)}</button>
              <button type="button" className="is-main" disabled={busy} onClick={() => send({ do: "argue", number: num, comps, points })}>Make your case</button>
            </>
          )}
        </footer>
      ) : null}
    </div>, document.body);
}
