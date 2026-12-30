import React from "react";
import PlayerHeadshot from "../PlayerHeadshot";
import { ensurePlayerHeadshotFields } from "../../utils/playerHeadshots";
import { money } from "../kit";

/* Another GM is on the phone: what he wants, what he gives, and whether it is fair. */

const arr = (x) => (Array.isArray(x) ? x : []);
const has = (v) => v !== undefined && v !== null && v !== "" && Number.isFinite(Number(v));
const nth = (n) => ["", "1st", "2nd", "3rd"][Number(n)] || `${n}th`;
const years = (n) => `${n} ${Number(n) === 1 ? "year" : "years"}`;

export function verdict(give, get) {
  const rel = give > 0 ? (get - give) / give : get > 0 ? 1 : 0;
  if (Math.abs(rel) <= 0.06) return ["A fair trade", "even"];
  if (rel > 0.25) return ["A steal for you", "good"];
  if (rel > 0) return ["A bit better for you", "good"];
  return rel < -0.25 ? ["You give far too much", "bad"] : ["A bit better for them", "bad"];
}

function season(a) {
  if (!(Number(a.gp) > 0)) return a.level && a.level !== "NHL" ? (a.level === "Prospect" ? "Not signed yet" : `Plays in the ${a.level}`) : "No games this season";
  if (String(a.pos).toUpperCase() === "G") return `${a.gp} games${has(a.sv_pct) ? `, ${Number(a.sv_pct).toFixed(3).replace(/^0/, "")} saves` : ""}`;
  const n = (v, w) => `${v ?? 0} ${w}${Number(v) === 1 ? "" : "s"}`;
  return `${n(a.g, "goal")}, ${n(a.a, "assist")} in ${n(a.gp, "game")}`;
}

const worth = (v) => Math.max(0, Math.round(Number(v) || 0));
const Worth = ({ a }) => <span className="cll-worth"><b>{worth(a.value)}</b>value</span>;

function Asset({ a }) {
  if (a.type === "pick") return <li className="cll-pick"><b>{a.year}</b><strong>{nth(a.round)} round pick</strong>{has(a.value) ? <Worth a={a} /> : null}</li>;
  const hit = a.cap_full_m ?? a.cap_m;
  const left = a.years ?? a.years_remaining;
  return (
    <li>
      <span className="cll-face"><PlayerHeadshot player={ensurePlayerHeadshotFields({ ...a, ...(a.headshot || {}), position: a.pos })} size="sm" flag={null} number={null} showFlag={false} /></span>
      <div>
        <strong>{a.name}</strong>
        <small>{[a.pos, has(a.age) ? `age ${a.age}` : ""].filter(Boolean).join(", ")}{Number(hit) > 0 ? `. ${money(hit)}${has(left) && Number(left) > 0 ? ` for ${years(left)}` : ""}` : ""}</small>
        <small>{season(a)}</small>
      </div>
      <span className="cll-num is-ovr"><b>{has(a.ovr) ? Math.round(a.ovr) : "?"}</b>OVR</span>
      <span className="cll-num is-pot"><b>{has(a.pot) ? Math.round(a.pot) : "?"}</b>POT</span>
      {has(a.value) ? <Worth a={a} /> : null}
    </li>
  );
}

export default function CallCard({ offer, daysLeft }) {
  // the totals are the numbers printed on the cards, added up
  const total = (list, whole) => (arr(list).length && arr(list).every((a) => has(a.value)) ? arr(list).reduce((t, a) => t + worth(a.value), 0) : Number(whole) || 0);
  const give = total(offer.user_gives, offer.user_gives_value);
  const get = total(offer.user_gets, offer.user_gets_value);
  const [word, tone] = verdict(give, get);
  const cap = (l) => arr(l).reduce((t, a) => t + (Number(a.cap_m ?? a.cap_full_m) || 0), 0);
  const room = cap(offer.user_gives) - cap(offer.user_gets);
  const share = Math.max(8, Math.min(92, (100 * Math.max(0, get)) / Math.max(0.1, Math.max(0, give) + Math.max(0, get))));
  const diff = Math.round(get) - Math.round(give);
  const side = (title, list, none) => (
    <section>
      <h4>{title}</h4>
      {arr(list).length ? <ul>{arr(list).map((a) => <Asset key={`${a.type}-${a.id}`} a={a} />)}</ul> : <p>{none}</p>}
    </section>
  );
  return (
    <div className="cll">
      <div className={`cll-top is-${tone}`}>
        <div className="cll-score">
          <p><b>{worth(give)}</b>value you give</p>
          <strong>{word}<small>{diff === 0 ? "Same value both ways" : diff > 0 ? `You gain ${diff} in value` : `You lose ${-diff} in value`}</small></strong>
          <p><b>{worth(get)}</b>value you get</p>
        </div>
        <div className="cll-scale" aria-hidden="true"><i style={{ width: `${100 - share}%` }} /><i style={{ width: `${share}%` }} /></div>
      </div>
      {offer.desperate ? <p className="cll-note"><b>They are desperate.</b> {offer.desperation?.reason || offer.desperate_note || "It will not last."}</p> : null}
      <div className="cll-sides">
        {side("You give", offer.user_gives, "Nothing.")}
        {side("You get", offer.user_gets, "Nothing. They only take the contract.")}
      </div>
      <ul className="cll-facts">
        <li><b>They said yes</b>Accept and it is done</li>
        <li><b>{Math.abs(room) < 0.005 ? "No change" : money(Math.abs(room))}</b>{Math.abs(room) < 0.005 ? "to your cap" : room > 0 ? "more cap space" : "less cap space"}</li>
        {daysLeft != null ? <li><b>{daysLeft <= 0 ? "Today" : `${daysLeft} ${daysLeft === 1 ? "day" : "days"}`}</b>{daysLeft <= 0 ? "is the last day" : "left to answer"}</li> : null}
      </ul>
      {arr(offer.send_downs).length ? <p className="cll-note">{offer.send_downs.join(", ")} would go to the AHL to make room.</p> : null}
      {offer.fills_need ? <p className="cll-note">This helps your {offer.fills_need} group.</p> : null}
      <p className="cll-key">Trade value is what other clubs would pay for him. Higher is better.</p>
    </div>
  );
}
