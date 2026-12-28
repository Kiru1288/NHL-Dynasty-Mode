import React, { useState } from "react";
import { flagApiUrl } from "../../utils/countryFlags";
import { TeamLogoMark } from "../../screens/statsCentral/cells";

/* GM Office, "Games abroad": pick a city, pick two things to do there, and see which countries follow you (backend: services/games_abroad.py). */

const Flag = ({ code, country, size = 40 }) => <img className="abr-flag" src={flagApiUrl(code, size * 2)} alt={country} width={size} height={Math.round(size * 0.67)} onError={(e) => { e.currentTarget.style.display = "none"; }} />;
const day = (iso) => new Date(`${iso}T12:00:00`).toLocaleDateString("en-US", { month: "long", day: "numeric" });
const Mark = ({ t }) => <TeamLogoMark team={{ team_id: t.id, id: t.id, abbreviation: t.abbr, abbr: t.abbr, name: t.name }} size="table" />;

function Locals({ men, country, Face }) {
  if (!men.length) return <p className="abr-none">Nobody on your club is from {country}.</p>;
  return (
    <div className="abr-men"><b>{men.length === 1 ? "Playing at home" : `${men.length} men playing at home`}</b>
      <ul>{men.slice(0, 5).map((p) => <li key={p.id}><Face p={p} size="sm" /><span>{p.name.split(" ").slice(-1)[0]}</span></li>)}</ul></div>
  );
}

export default function AbroadDesk({ data, act, reload, Face }) {
  const d = data.abroad;
  const [city, setCity] = useState("");
  const [plans, setPlans] = useState([]);
  const go = async (body) => { const r = await act({ action: "abroad", ...body }); if (r?.ok) reload(); };
  const flip = (k) => setPlans((p) => (p.includes(k) ? p.filter((x) => x !== k) : [...p, k].slice(-2)));
  const t = d.trip;
  const spot = d.offer?.spots.find((x) => x.city === city);
  return (
    <div className="agt abr">
      {d.offer ? (
        <>
          <section className="agt-one abr-top">
            <div><h2>One home game in Europe</h2><p>Your men from that country play their best game of the year. The flight costs everybody energy. If the country falls for you, its free agents come <b>for less money</b>.</p></div>
            <strong>{d.offer.left ? `${d.offer.left} day${d.offer.left === 1 ? "" : "s"} left` : "Last day"}</strong>
          </section>
          <div className="abr-spots">{d.offer.spots.map((x) => (
            <article key={x.city} className={`agt-one${city === x.city ? " is-mine" : ""}`}>
              <header><Flag code={x.code} country={x.country} size={64} /><div><h3>{x.city}</h3><p>{x.arena}, {x.seats.toLocaleString()} seats</p></div></header>
              <p className="abr-game"><Mark t={x.away} /><span><b>{x.away.name}</b>{day(x.iso)}</span>{x.km ? <em>{x.km.toLocaleString()} km</em> : null}</p>
              <Locals men={x.locals} country={x.country} Face={Face} />
              <button type="button" className={`gmo-btn${city === x.city ? " gmo-btn--go" : ""}`} onClick={() => setCity(x.city)}>{city === x.city ? "Picked" : `Pick ${x.city}`}</button>
            </article>))}</div>
          <section className="agt-one abr-plans">
            <h2>Two free days. Pick two things.</h2>
            <ul>{d.plans.map((p) => (
              <li key={p.key}><button type="button" aria-pressed={plans.includes(p.key)} onClick={() => flip(p.key)}><b>{p.name}</b><span>{p.does}</span></button></li>))}</ul>
            <div className="abr-go">
              <button type="button" className="gmo-btn" onClick={() => go({ do: "stay" })}>Stay home this year</button>
              <button type="button" className="gmo-btn gmo-btn--go" disabled={!spot || plans.length !== 2} onClick={() => go({ do: "go", city, plans })}>{!spot ? "Pick a city first" : plans.length !== 2 ? `Pick ${2 - plans.length} more thing${plans.length === 1 ? "" : "s"} to do` : `Fly to ${city}`}</button>
            </div>
          </section>
        </>) : null}
      {t ? (
        <section className="agt-one abr-trip">
          <Flag code={t.code} country={t.country} size={120} />
          <div>
            <h2>{t.status === "done" ? `${t.result.home_goals} - ${t.result.away_goals} in ${t.city}` : `You play in ${t.city}`}</h2>
            <p><b>{t.away.name}</b>, {day(t.iso)} at {t.arena}{d.in_days > 0 ? `, in ${d.in_days} day${d.in_days === 1 ? "" : "s"}` : ""}.</p>
            <p>{t.plans.map((k) => d.plans.find((p) => p.key === k).name).join(" and ")}.{t.love ? <b className="is-good"> {t.country} likes you {t.love} points more.</b> : null}</p>
            {t.kids?.length ? <ul className="abr-kids">{t.kids.map((k) => <li key={k.id}><b>{k.name}</b>Scouted {k.was}% to {k.now}%</li>)}</ul> : null}
          </div>
          <Locals men={t.locals} country={t.country} Face={Face} />
        </section>) : null}
      <section className="agt-one">
        <h2>Who follows your club</h2>
        <p>From {d.loved} up, free agents from that country want to come and ask for less.</p>
        <ul className="abr-fans">{d.fans.map((f) => (
          <li key={f.country} className={f.fans >= d.loved ? "is-loved" : ""}><Flag code={f.code} country={f.country} /><b>{f.country}</b><i><u style={{ width: `${f.fans}%` }} /><s style={{ left: `${d.loved}%` }} /></i><strong>{f.fans}</strong><span>{f.men ? `${f.men} on your club` : ""}</span></li>))}</ul>
      </section>
      {!d.offer && !t ? <section className="agt-one abr-wait"><p><b>No trip this season.</b> The league asks before the season, about every other year.{d.cpu ? ` This fall it is ${d.cpu.home.name} against ${d.cpu.away.name} in ${d.cpu.city}.` : ""}</p></section> : null}
      {d.log.length ? (
        <section className="agt-one">
          <h2>Where you have been</h2>
          <ul className="abr-log">{d.log.map((x) => <li key={x.season}><Flag code={x.code} country={x.country} /><b>{x.city}</b><span>{x.season}, against {x.away.name}</span><strong>{x.us} - {x.them}</strong></li>)}</ul>
        </section>) : null}
    </div>
  );
}
