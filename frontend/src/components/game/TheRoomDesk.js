import React, { useState } from "react";
import PlayerHeadshot from "../PlayerHeadshot";
import { ensurePlayerHeadshotFields } from "../../utils/playerHeadshots";

/* GM Office, "The room": who is friends with whom, who is alone, and whom your players can call (backend: services/the_room.py). */

const NAMES = ["The core", "Second group", "Third group", "Fourth group", "Fifth group", "Sixth group", "Seventh group"];
const men = (n) => `${n} player${n === 1 ? "" : "s"}`;

function Face({ r }) {
  return <span className="fd-face"><PlayerHeadshot player={ensurePlayerHeadshotFields({ player_id: r.id, name: r.name, position: r.pos, age: r.age, ...(r.face || {}) })} size="md" flag={null} number={null} showFlag={false} /></span>;
}

function Alone({ r, d, send }) {
  const [who, setWho] = useState((r.with.find((x) => x.weeks) || r.with[0])?.id || "");
  const pick = r.with.find((x) => x.id === who);
  const full = d.mates >= d.max_mates;
  return (
    <li className="rom-alone">
      <Face r={r} />
      <span><b>{r.name}</b>{r.pos}, {r.age} years, {r.ovr} overall</span>
      {r.mate ? (
        <div className="rom-mate">
          <span>Shares a room with <b>{r.mate.name}</b></span>
          <i role="img" aria-label={`${r.mate.pct}% of the way to a friendship`}><em style={{ width: `${r.mate.pct}%` }} /></i>
          <button type="button" className="gmo-btn" onClick={() => send({ do: "unmate", id: r.id })}>Change</button>
        </div>
      ) : (
        <div className="rom-mate">
          <select aria-label={`Roommate for ${r.name}`} value={who} onChange={(e) => setWho(e.target.value)}>
            {r.with.map((x) => <option key={x.id} value={x.id}>{x.name} ({x.weeks ? `${x.weeks} week${x.weeks === 1 ? "" : "s"}` : "no match"})</option>)}
          </select>
          <button type="button" className="gmo-btn gmo-btn--go" disabled={full || !pick?.weeks} onClick={() => send({ do: "mate", id: r.id, with: who })}>{full ? `Limit: ${d.max_mates} pairs` : "Make them roommates"}</button>
        </div>
      )}
    </li>
  );
}

export default function TheRoomDesk({ data, act, reload }) {
  const d = data.room;
  const send = async (body) => { const r = await act({ action: "room", ...body }); if (r?.ok) reload(); };
  return (
    <div className="agt rom">
      {d.alone.length ? (
        <section className="agt-ask rom-top">
          <div>
            <h2>{d.alone.length === 1 ? `${d.alone[0].name} has no friend here` : `${d.alone.length} players have no friend here`}</h2>
            <p>A lonely player slowly loses heart and plays worse. Give him a roommate on the road. The list shows how long until they are friends.</p>
          </div>
          <ul className="aft-list">{d.alone.map((r) => <Alone key={`${r.id}${r.mate?.id || ""}`} r={r} d={d} send={send} />)}</ul>
        </section>
      ) : null}
      <section className="agt-one">
        <header className="rom-head"><h2>Who is friends with whom</h2><p>Trade a player and his close friends are down for weeks. The number shows how many close friends he would leave behind.</p></header>
        <div className="rom-groups">
          {d.groups.map((g, i) => (
            <div key={g[0].id}>
              <h3>{NAMES[i] || "Small group"} <small>{men(g.length)}</small></h3>
              <ul className="aft-list">
                {g.map((r) => (
                  <li key={r.id} className="aft-row"><Face r={r} /><span><b>{r.name}</b>{r.best ? `${r.best.name}: ${r.best.why}` : ""}</span><strong className={r.close >= 4 ? "is-many" : r.close ? "is-some" : ""}>{r.close}</strong></li>
                ))}
              </ul>
            </div>
          ))}
        </div>
      </section>
      <section className="agt-one">
        <header className="rom-head"><h2>Friends who need a contract</h2><p>Ask your player to call him. He then wants to come here more, and asks for a little less. {d.left ? `${d.left} of 3 calls left this season.` : "All 3 calls of this season are used."}</p></header>
        {d.calls.length ? (
          <ul className="aft-list rom-calls">
            {d.calls.map((r) => (
              <li key={r.id} className="aft-row"><Face r={r} />
                <span><b>{r.name}</b>{r.pos}, {r.age} years, {r.ovr} overall. {r.club === "Free agent" ? "Free agent" : `${r.club}, contract ends this summer`}</span>
                <span><b>{r.friend}</b>{r.why}{r.more ? `, and ${r.more} more friend${r.more === 1 ? "" : "s"} here` : ""}</span>
                {r.called ? <strong className="is-some">Called</strong> : <button type="button" className="gmo-btn gmo-btn--go" disabled={!d.left} onClick={() => send({ do: "call", id: r.id, with: r.friend_id })}>Ask him to call</button>}
              </li>
            ))}
          </ul>
        ) : <p>Nobody on the market is a close friend of one of your players right now.</p>}
      </section>
    </div>
  );
}
