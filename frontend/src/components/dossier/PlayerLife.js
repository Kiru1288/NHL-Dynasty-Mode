import React, { useEffect, useState } from "react";
import { api } from "../../services/api";
import { CareerCard } from "../legacy/CareerStories";
import { seasonLabel } from "../legacy/legacyApi";
import { Track } from "../storylines/LifeDesk";
import "../kit/LifeStories.css";

/* The "Life" page of a player file: why his season looks the way it does, what is on his mind,
   and the storylines behind him. Comes from services/career_years.player_life. */

const AFTER = { kept: ["Kept it up", "is-good"], fell: ["Fell off", "is-bad"], normal: ["Back to normal", "is-mid"], open: ["", ""] };

function Year({ now }) {
  const gap = now.early ? "Too early to call" : now.pace === 0 ? "Scoring what his rating says" : `Scoring ${Math.abs(now.pace)}% ${now.pace > 0 ? "above" : "below"} his rating`;
  return (
    <section className="plf-year">
      <header className={`is-${now.tone}`}>
        <h3>{now.title}</h3>
        <p><b>{now.g} goals, {now.pts} points</b> in {now.gp} games. {gap}.</p>
      </header>
      <ul>
        {now.rows.map((r) => (
          <li key={r.key} className={`is-${r.tone}`}>
            <small>{r.label}</small>
            <strong>{r.word}</strong>
            <dl>{r.parts.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>
          </li>
        ))}
      </ul>
      {now.last ? <p className="plf-last"><b>Will it last?</b> {now.last}</p> : null}
    </section>
  );
}

function Past({ rows }) {
  return (
    <section className="plf-past">
      <h3>Past career years</h3>
      <ul>
        {rows.map((r) => (
          <li key={r.year}>
            <b>{seasonLabel(r.year)}</b>
            <p><strong>{r.g} goals, {r.pts} points</strong>{r.why.length ? ` because ${r.why.join(" and ")}` : ""}. {r.after_text}</p>
            {AFTER[r.after]?.[0] ? <em className={AFTER[r.after][1]}>{AFTER[r.after][0]}</em> : null}
          </li>
        ))}
      </ul>
    </section>
  );
}

export default function PlayerLife({ playerId, revision }) {
  const [state, setState] = useState({ d: null, err: "" });
  useEffect(() => {
    if (!playerId) return undefined;
    let live = true;
    setState({ d: null, err: "" });
    api.get(`/api/franchise/player/${encodeURIComponent(playerId)}/life`, { timeout: 20000 })
      .then(({ data }) => live && setState({ d: data, err: "" }))
      .catch((e) => live && setState({ d: null, err: e?.response?.status === 404 ? "Restart the game server to open this page." : "Could not load his story. Try again." }));
    return () => { live = false; };
  }, [playerId, revision]);
  const { d, err } = state;
  if (!d) return <p className="dk-none">{err || "Loading his story"}</p>;
  const { year, mood, story, career } = d;
  const past = year?.past || [];
  if (!year && !mood && !story && !career) return <p className="dk-none">Nothing to tell yet.</p>;
  return (
    <div className="lfs plf">
      {year?.now ? <Year now={year.now} /> : null}
      {mood ? (
        <section className="plf-mind">
          <h3>On his mind</h3>
          <dl>
            <div className={`is-${mood.tone}`}><dt>Mood</dt><dd>{mood.word}</dd>{mood.why[0] ? <p>{mood.why[0]}</p> : null}</div>
            {d.want ? <div><dt>Wants to</dt><dd>{d.want}</dd></div> : null}
            {d.fear ? <div><dt>Dreads</dt><dd>{d.fear}</dd></div> : null}
          </dl>
        </section>
      ) : null}
      {story ? (
        <section className="plf-now">
          <h3>His story now: {story.title}</h3>
          <Track story={story} />
          {story.choices.length ? <p className="lfs-did">He is waiting for your call. Answer him in Storylines, Player lives.</p> : story.choice ? <p className="lfs-did">You chose: {story.choice}</p> : null}
        </section>
      ) : null}
      {past.length ? <Past rows={past} /> : null}
      {career ? <section><h3>The stories that shaped him</h3><CareerCard row={career} /></section> : null}
    </div>
  );
}
