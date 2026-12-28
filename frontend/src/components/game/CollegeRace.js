import React, { useRef, useState } from "react";
import PlayerHeadshot from "../PlayerHeadshot";
import { ensurePlayerHeadshotFields } from "../../utils/playerHeadshots";

/* GM Office, "College race": ten days in March when the best undrafted college players pick a club (backend: services/college_race.py). */

const ORD = ["", "1st", "2nd", "3rd", "4th", "5th", "6th"];
const ORDER = ["play", "spot", "win", "grow"];
const HEARD = { good: "He liked it", even: "He listened", bad: "He hated it" };
const POS = { C: "Center", LW: "Left wing", RW: "Right wing", D: "Defense", G: "Goalie" };
const Face = ({ m }) => <span className="fd-face"><PlayerHeadshot player={ensurePlayerHeadshotFields({ player_id: m.id, name: m.name, position: m.pos, age: m.age, ...(m.face || {}) })} size="md" flag={null} number={null} showFlag={false} /></span>;

export default function CollegeRace({ data, act, reload }) {
  const d = data.race;
  const [id, setId] = useState(d.men[0].id);
  const one = useRef(null);
  const m = d.men.find((x) => x.id === id) || d.men[0];
  const open = d.status === "open";
  const send = async (what) => { const r = await act({ action: "race", do: what, player_id: m.id }); if (r?.ok) reload(); };
  const pick = (x) => { setId(x); if (window.innerWidth <= 860) setTimeout(() => one.current?.scrollIntoView({ block: "start" }), 30); };
  const mine = d.men.filter((x) => x.mine);
  const full = d.slots[0] >= d.slots[1];
  const dead = !d.calls || m.left < 1;
  return (
    <div className="agt crc">
      <section className="agt-ask crc-top">
        <div>
          <h2>{open ? "Win over a college player" : mine.length ? `${mine.map((x) => x.name).join(" and ")} chose you` : "Nobody chose you this year"}</h2>
          <p>{open ? "Nobody drafted these six, and every club wants them. All clubs pay the same, so the club that fits him best wins." : "The college race is over. The next one starts in March."}</p>
          {full && open ? <p><b>You have {d.slots[0]} of {d.slots[1]} contracts. Free one, or nobody can sign with you.</b></p> : null}
          {(d.promise || []).map((p) => <p key={p.id}><b>You promised {p.name} {d.games} NHL games this season. He has {p.gp}.</b></p>)}
        </div>
        {open ? (
          <dl>
            <div><dt>Calls left</dt><dd>{d.calls}</dd></div>
            <div><dt>{d.days === 1 ? "Day left" : "Days left"}</dt><dd>{d.days}</dd></div>
          </dl>
        ) : null}
      </section>
      <div className="agt-main">
        <nav className="agt-list" aria-label="College players">
          {d.men.map((x) => (
            <button type="button" key={x.id} aria-pressed={x.id === m.id} className={`${x.id === m.id ? "is-on " : ""}${x.mine ? "is-good" : ""}`} onClick={() => pick(x.id)}>
              <Face m={x} />
              <span><b>{x.name}</b><em>{x.pos}, overall {x.ovr}</em></span>
              <small>{open ? `You are ${ORD[x.place]}` : x.mine ? "Yours" : x.to ? `Chose ${x.to}` : "Stays in school"}{open && (x.known || Object.keys(x.tried).length) ? <i>Called</i> : null}</small>
            </button>
          ))}
        </nav>
        <section className="agt-one" key={m.id} ref={one}>
          <header>
            <div>
              <small>{POS[m.pos] || m.pos}, {m.age} years old, {m.school}</small>
              <h2>{m.name}</h2>
              <p>{m.pos === "G" ? `${m.gp} games${m.sv ? `, ${m.sv.toFixed(3)} save rate` : ""}` : `${m.g} goals and ${m.a} assists in ${m.gp} games`} this season.</p>
            </div>
            <div className="agt-trust"><small>Overall now</small><strong>{m.ovr}</strong><p>Your scouts say he can reach {m.low === m.high ? m.high : `${m.low} to ${m.high}`}.</p></div>
          </header>
          {open ? (
            <div className="crc-say">
              <div className="crc-ask">
                <h3>{m.wants.length ? <>He wants: <mark>{m.wants[0].toLowerCase()}</mark></> : "You do not know what he wants yet"}</h3>
                {!m.known ? <button type="button" className="gmo-btn gmo-btn--go" disabled={dead} onClick={() => send("ask")}>Ask what he wants</button> : null}
              </div>
              <ul>
                {ORDER.map((k) => (
                  <li key={k} className={m.tried[k] ? `is-${m.tried[k]}` : ""}>
                    <button type="button" className="gmo-btn" disabled={dead || !!m.tried[k]} onClick={() => send(k)}>{d.pitch[k]}</button>
                    <p>{m.tried[k] ? <b>{HEARD[m.tried[k]]}</b> : `${m.facts[k]}.`}</p>
                  </li>
                ))}
              </ul>
              <p>{!d.calls ? "You have used all your calls." : m.left < 1 ? "He has heard enough from you." : `Each button is one call. He takes ${m.left} more from you.`}</p>
            </div>
          ) : <div><h3>{m.mine ? "He chose you" : m.to ? `He chose the ${m.to_name}` : "He stays in school"}</h3><p>{m.why}.</p>{m.wants.length > 1 ? <p>What he cared about: {m.wants[0].toLowerCase()}, then {m.wants[1].toLowerCase()}.</p> : null}</div>}
          <div>
            <h3>{open ? "Who he likes today" : "Who he liked"}</h3>
            <ol className="crc-bars">
              {m.clubs.map((c) => <li key={c.abbr} className={c.mine ? "is-mine" : ""}><b>{c.mine ? "You" : c.abbr}</b><span><i style={{ width: `${c.bar}%` }} /></span></li>)}
            </ol>
            {m.news.map((n) => <p key={n}>{n}</p>)}
          </div>
        </section>
      </div>
    </div>
  );
}
