import React from "react";

/* GM Office, "Emergency goalie": pick the local who plays when every goalie is hurt (backend: services/emergency_goalie.py). */

export default function EbugDesk({ data, act, reload, Face }) {
  const { men, pick, tonight, past, man, open } = data.ebug;
  const go = async (body) => { const r = await act({ action: "ebug", ...body }); if (r?.ok) reload(); };
  const card = (m, on) => (
    <article key={m.id} className={`ebg-man${on ? " is-on" : ""}`}>
      <Face p={{ id: m.id, name: m.name, pos: "G", age: m.age, avatar_seed: m.seed }} />
      <div><h3>{m.name}</h3><small>{m.job}, {m.age}</small></div>
      <strong title="Overall">{m.ovr}</strong>
      <p>{m.back ? "Your fans still talk about his night. " : ""}{m.line}</p>
      {on ? null : <button type="button" className="gmo-btn gmo-btn--go" onClick={() => go({ do: "pick", id: m.id })}>Give him the seat</button>}
    </article>);
  return (
    <div className="agt ebg">
      {tonight ? (
        <section className="agt-one ebg-now">
          <h2>{tonight.us ? `${man.name} plays for you tonight` : `${man.name} plays against you tonight`}</h2>
          <p>{tonight.us ? `Both your goalies were hurt in the warm-up. The ${tonight.opp} are waiting.` : `The ${tonight.opp} have no goalie left, and he has to help whoever needs him.`}{tonight.us && !tonight.set ? " What do you tell him?" : ""}</p>
          {tonight.us && !tonight.set ? (
            <div className="ebg-talk">
              <button type="button" aria-pressed={tonight.talk !== "wild"} className={tonight.talk !== "wild" ? "is-on" : ""} onClick={() => go({ do: "talk", how: "calm" })}><b>“Just stop the next puck.”</b>He plays a little better than usual: about {man.ovr + 3}.</button>
              <button type="button" aria-pressed={tonight.talk === "wild"} className={tonight.talk === "wild" ? "is-on" : ""} onClick={() => go({ do: "talk", how: "wild" })}><b>“Have the night of your life.”</b>Anything from {man.ovr - 5} to {man.ovr + man.lift + 4}.</button>
            </div>) : null}
        </section>) : null}
      <section className="agt-one">
        <h2>{open ? "Who gets the seat?" : pick ? "Your man this season" : "Nobody yet"}</h2>
        <p>{men.length ? "He watches every home game. If all the goalies of a club get hurt, he has to play: for you, or for the visitors." : "The locals try out when camp opens."}</p>
        <div className="ebg-men">{(open ? men : men.filter((m) => m.id === pick)).map((m) => card(m, m.id === pick))}</div>
      </section>
      {past.length ? (
        <section className="agt-one"><h2>Their big nights</h2>
          <ul className="ebg-past">{past.map((p) => <li key={p.season + p.name}><span>{p.season}</span><div><b>{p.name}, {p.job.toLowerCase()}</b><br />{p.us ? `Played for you against the ${p.opp}` : `Played against you for the ${p.opp}`}. Stopped {p.saves} of {p.shots} shots.</div><b>{p.won ? "Won" : "Lost"}</b></li>)}</ul>
        </section>) : null}
    </div>
  );
}
