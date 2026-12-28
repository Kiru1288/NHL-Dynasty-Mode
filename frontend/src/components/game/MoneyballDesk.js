import React, { useEffect, useState } from "react";
import PlayerHeadshot from "../PlayerHeadshot";
import { ensurePlayerHeadshotFields } from "../../utils/playerHeadshots";
import { useGameUI } from "../../game/GameUIContext";
import { SCREENS } from "../../game/constants";

/* GM Office, "Moneyball": mix your own stat, test it, and shop with it (backend: services/moneyball.py). */

const m = (v) => `$${Number(v).toFixed(1)}M`;

function Man({ r, children }) {
  return (
    <li className={r.mine ? "is-mine" : ""}>
      <strong>{r.num}</strong>
      <span className="fd-face"><PlayerHeadshot player={ensurePlayerHeadshotFields({ player_id: r.id, name: r.name, position: r.pos, age: r.age, ...(r.face || {}) })} size="md" flag={null} number={null} showFlag={false} /></span>
      <span className="mny-who"><b>{r.name}</b>{r.club}, {r.pos}, {r.ovr} overall</span>
      {children}
    </li>
  );
}

export default function MoneyballDesk({ data, act, reload }) {
  const d = data.number;
  const { setScreen, setPendingTradeSeed } = useGameUI();
  const [mix, setMix] = useState(d.mix);
  const [name, setName] = useState(d.name);
  useEffect(() => { setMix(d.mix); setName(d.name); }, [d]);
  const used = Object.keys(mix).length;
  const same = JSON.stringify(Object.entries(mix).sort()) === JSON.stringify(Object.entries(d.mix).sort()) && name === d.name;
  const set = (k, v) => setMix((old) => { const n = { ...old }; if (v) n[k] = v; else delete n[k]; return n; });
  const save = async () => { const r = await act({ action: "number", mix, name }); if (r?.ok) reload(); };
  const talk = (r) => { setPendingTradeSeed?.({ partnerId: r.club_id, playerId: r.id }); setScreen(SCREENS.TRADE); };
  const t = d.test;
  return (
    <div className="agt mny">
      <div className="mny-top">
        <section className="agt-one mny-mix">
          <header>
            <h2>Mix your number</h2>
            <b className={used > d.limit ? "is-over" : ""}>{used} of {d.limit} ingredients</b>
          </header>
          <p>Pick what wins hockey games. More bars count more.</p>
          <div className="mny-ready">{d.ready.map((r) => <button type="button" key={r.name} onClick={() => { setMix(r.mix); setName(r.name); }}>{r.name}</button>)}</div>
          <ul>
            {d.stats.map((s) => {
              const v = mix[s.key] || 0;
              return (
                <li key={s.key} className={v ? "is-on" : ""}>
                  <span><b>{s.name}</b>{s.line}</span>
                  <div role="group" aria-label={`${s.name}, weight ${v} of 5`}>
                    {[1, 2, 3, 4, 5].map((n) => <button type="button" key={n} aria-label={`${s.name} ${n}`} aria-pressed={v >= n} className={v >= n ? "is-on" : ""} disabled={!v && used >= d.limit} onClick={() => set(s.key, v === n ? 0 : n)} />)}
                  </div>
                </li>
              );
            })}
          </ul>
          <p>Your analytics room is level {d.room}. A better room handles more ingredients.</p>
        </section>

        <div className="mny-side">
          <section className={`agt-one mny-test ${!t ? "" : t.better ? "is-good" : t.same ? "" : "is-bad"}`}>
            <label>Name<input value={name} maxLength={22} onChange={(e) => setName(e.target.value)} /></label>
            {t ? (
              <>
                <h2>{!same ? "Test your new mix" : t.better ? `${d.name} works` : t.same ? `${d.name} is as good as counting points` : `${d.name} is worse than counting points`}</h2>
                <ul className={same ? "" : "is-old"}>
                  <li><span>60 players {d.name} liked most</span><i style={{ width: `${Math.max(2, (t.mine - 44) * 6)}%` }} /><b>{t.mine.toFixed(1)}%</b></li>
                  <li><span>60 players with the most points</span><i style={{ width: `${Math.max(2, (t.points - 44) * 6)}%` }} /><b>{t.points.toFixed(1)}%</b></li>
                  <li><span>Everyone</span><i style={{ width: `${Math.max(2, (t.all - 44) * 6)}%` }} /><b>{t.all.toFixed(1)}%</b></li>
                </ul>
                <p>The players were picked with stats from {t.when}. The bars show the share of goals their teams have won since then with them on the ice.</p>
              </>
            ) : <><h2>No test yet</h2><p>The test needs half a season of games. Come back after the All-Star break.</p></>}
            <button type="button" className="gmo-btn gmo-btn--go" disabled={same || !used || used > d.limit} onClick={save}>{same ? "Change the mix to test again" : "Test this number"}</button>
          </section>
          {d.league.length ? (
            <section className="agt-one">
              <h3>Best in the league {d.when}</h3>
              <ul className="mny-men is-thin">{d.league.slice(0, 6).map((r) => <Man key={r.id} r={r} />)}</ul>
            </section>
          ) : null}
        </div>
      </div>

      {d.bargains.length ? (
        <section className="agt-one">
          <h2>Bargains by {d.name}</h2>
          <p>Paid less than other players with the same number. Players on their first contract are left out.</p>
          <ul className="mny-men mny-buy">
            {d.bargains.map((r) => (
              <Man key={r.id} r={r}>
                <span className="mny-pay"><b>{m(r.cap)}</b>paid</span>
                <span className="mny-pay is-good"><b>{m(r.worth)}</b>worth</span>
                <button type="button" className="gmo-btn" onClick={() => talk(r)}>Talk trade</button>
              </Man>
            ))}
          </ul>
        </section>
      ) : null}

      {d.mine.length ? (
        <section className="agt-one">
          <h2>Your team by {d.name}</h2>
          <ul className="mny-men mny-team">
            {d.mine.map((r) => (
              <Man key={r.id} r={{ ...r, mine: false }}>
                <span className={`mny-pay ${r.elc ? "" : r.worth - r.cap >= 1 ? "is-good" : r.cap - r.worth >= 1 ? "is-bad" : ""}`}><b>{r.elc ? "First deal" : m(r.cap)}</b>{r.elc ? "" : r.worth - r.cap >= 1 ? `worth ${m(r.worth)}` : r.cap - r.worth >= 1 ? `worth ${m(r.worth)}` : "fair pay"}</span>
              </Man>
            ))}
          </ul>
        </section>
      ) : null}
    </div>
  );
}
