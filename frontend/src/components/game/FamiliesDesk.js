import React, { useState } from "react";
import PlayerHeadshot from "../PlayerHeadshot";
import { ensurePlayerHeadshotFields } from "../../utils/playerHeadshots";

/* GM Office, "Families": brothers in the league, and which of them you could bring together (backend: services/families.py). */

const GROUPS = [["with", "Together at your club"], ["could", "A brother plays somewhere else"], ["draft", "A brother in this year's draft"], ["rest", "Around the league"]];

function Man({ m }) {
  return (
    <li className={m.mine ? "is-mine" : ""}>
      <span className="fd-face"><PlayerHeadshot player={ensurePlayerHeadshotFields({ player_id: m.id, name: m.name, position: m.pos, age: m.age, ...(m.face || {}) })} size="md" flag={null} number={null} showFlag={false} /></span>
      <span><b>{m.name}</b>{m.level === "Draft" ? "Draft prospect" : m.level === "Free agent" ? "Free agent" : `${m.club}${m.level === "NHL" ? "" : `, ${m.level}`}`}<br />{m.pos}, {m.age}{m.years ? `, ${m.years} ${m.years === 1 ? "year" : "years"} left` : ""}</span>
      {m.ovr ? <strong>{m.ovr}</strong> : null}
    </li>
  );
}

export default function FamiliesDesk({ data }) {
  const d = data.families;
  const [all, setAll] = useState(false);
  const top = d.families.find((f) => f.kind === "with" || f.kind === "could");
  const first = (m) => m.name.split(" ")[0];
  const and = (men) => men.map(first).join(" and ");
  const mine = top ? top.men.filter((m) => m.mine) : [];
  const rest = top ? top.men.filter((m) => !m.mine) : [];
  const head = !top ? "No brothers at your club" : `${and(mine)} ${top.name} ${mine.length > 1 ? "play" : "plays"} for you${rest.length ? `. ${and(rest)} ${rest.length > 1 ? "do" : "does"} not` : ""}`;
  return (
    <div className="agt fam">
      <section className="agt-one fam-top">
        <h2>{head}</h2>
        <ul>
          <li><b>{d.cut}% cheaper</b>A player asks for less where his brother plays.</li>
          <li><b>+1 overall</b>Brothers play a little better together in the NHL.</li>
          <li><b>Do not split them</b>Trade one away and the other is unhappy, and so is his agent.</li>
        </ul>
      </section>
      {GROUPS.map(([k, title]) => {
        const rows = d.families.filter((f) => f.kind === k);
        if (!rows.length) return null;
        const shown = k === "rest" && !all ? rows.slice(0, 6) : rows;
        return (
          <section key={k} className={`fam-group is-${k}`}>
            <h2>{title}</h2>
            <div>
              {shown.map((f) => (
                <article key={f.men[0].id} className="agt-one">
                  <h3>{f.name}</h3>
                  <ul>{f.men.map((m) => <Man key={m.id} m={m} />)}</ul>
                  {f.line && k !== "draft" ? <p>{f.line}</p> : null}
                </article>
              ))}
            </div>
            {rows.length > shown.length ? <button type="button" className="gmo-btn" onClick={() => setAll(true)}>Show all {rows.length}</button> : null}
          </section>
        );
      })}
    </div>
  );
}
