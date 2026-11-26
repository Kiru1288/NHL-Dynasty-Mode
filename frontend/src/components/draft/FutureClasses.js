import React, { useEffect, useState } from "react";
import { getFutureDraftBoards } from "../../services/franchiseService";
import { flagApiUrl } from "../../utils/countryFlags";

/**
 * Draft room → Future classes: a top-30 board for each of the next three draft classes.
 * Tags only (Solid / Good / Elite / Franchise / Generational / Transcendent), no ratings:
 * these kids are 14-16, and the further out the class, the shakier the read.
 * Backend: GET /api/franchise/future-draft-boards (youth_pipeline.future_board).
 */

const TAG_TONE = {
  Transcendent: "is-tr",
  Generational: "is-gen",
  Franchise: "is-fr",
  Elite: "is-el",
  Good: "is-good",
  Solid: "is-solid",
};
const TAG_KEYS = ["Transcendent", "Generational", "Franchise", "Elite", "Good", "Solid"];

function Tag({ tag }) {
  if (!tag) return <span className="fcl-tag is-none">Unranked</span>;
  return <span className={`fcl-tag ${TAG_TONE[tag] || ""}`}>{tag}</span>;
}

export default function FutureClasses() {
  const [data, setData] = useState(null);
  const [error, setError] = useState("");
  const [pick, setPick] = useState(0);

  useEffect(() => {
    let live = true;
    getFutureDraftBoards()
      .then((d) => live && setData(d))
      .catch((e) => live && setError(e?.message || "Couldn't load the future classes."));
    return () => { live = false; };
  }, []);

  if (error) return <div className="fcl"><p className="fcl-empty">{error}</p></div>;
  if (!data) return <div className="fcl"><p className="fcl-empty">Reading the minor-hockey reports…</p></div>;
  const classes = data.classes || [];
  const cls = classes[pick] || classes[0];
  if (!cls) return <div className="fcl"><p className="fcl-empty">No future classes yet.</p></div>;
  const fog = { 1: "Firm read", 2: "Early read", 3: "Very early read" }[cls.years_out] || "Early read";

  return (
    <div className="fcl">
      <header className="fcl-hero">
        <div>
          <span className="fcl-kicker">Future classes</span>
          <h2>The next three drafts</h2>
          <p>
            Real kids, years from the draft. They play the summer U15–U18 tournaments, join junior clubs at 16 and
            grow into their class. Nothing is locked: every summer each class is re-ranked on the year a kid had
            (production for his league, the summer tournaments, how much his game grew), so a Good can play his way
            to Elite and a Franchise can slip before his draft.
          </p>
        </div>
        <nav className="fcl-years" aria-label="Draft class">
          {classes.map((c, i) => (
            <button key={c.draft_year} type="button" className={i === pick ? "is-on" : ""} onClick={() => setPick(i)}>
              <b>{c.draft_year}</b>
              <small>{c.years_out === 1 ? "next year" : `in ${c.years_out} years`}</small>
            </button>
          ))}
        </nav>
      </header>

      <div className="fcl-body">
        <section className="fcl-board" aria-label={`${cls.draft_year} top 30`}>
          <div className="fcl-board-head">
            <span>Top 30 · {cls.draft_year} class</span>
            <em>{fog}</em>
          </div>
          <ol>
            {(cls.board || []).map((r) => (
              <li key={r.player_id || r.rank} className={`fcl-row ${TAG_TONE[r.tag] || ""}`}>
                <b className="fcl-rank">{r.rank}</b>
                {r.nationality ? <img className="fcl-flag" src={flagApiUrl(r.nationality, 48)} alt="" loading="lazy" /> : <i className="fcl-flag" />}
                <div className="fcl-name">
                  <strong>{r.name}</strong>
                  <small>{r.pos} · age {r.age}{r.club ? ` · ${r.club}` : ""}</small>
                </div>
                {r.move ? (
                  <span className={`fcl-move ${r.move > 0 ? "is-up" : "is-down"}`} title={r.move > 0 ? "Climbed a tier on his year" : "Slipped a tier on his year"}>
                    {r.move > 0 ? "▲" : "▼"}
                  </span>
                ) : r.ppg != null ? (
                  <span className="fcl-stock" title="Points per game this season">{r.ppg.toFixed(2)} P/GP</span>
                ) : r.stock > 0 ? (
                  <span className="fcl-stock" title="Youth tournament stock">▲{r.stock}</span>
                ) : <span />}
                <Tag tag={r.tag} />
              </li>
            ))}
          </ol>
        </section>

        <aside className="fcl-side">
          <div className="fcl-card">
            <h4>Class shape</h4>
            <div className="fcl-shape">
              {TAG_KEYS.map((k) => (
                <div key={k} className={cls.tag_counts?.[k] ? "" : "is-zero"}>
                  <Tag tag={k} />
                  <b>{cls.tag_counts?.[k] || 0}</b>
                </div>
              ))}
            </div>
            <p className="fcl-note">Class strength: <b>{cls.strength_read || "unknown"}</b></p>
          </div>
          <div className="fcl-card">
            <h4>What the tags mean</h4>
            <ul className="fcl-legend">
              <li><Tag tag="Transcendent" /> Once in a generation of generations. Everyone knows.</li>
              <li><Tag tag="Generational" /> A face-of-the-league talent at the top of a strong class.</li>
              <li><Tag tag="Franchise" /> Projects as a first-line, build-around player.</li>
              <li><Tag tag="Elite" /> Top-10 pick calibre.</li>
              <li><Tag tag="Good" /> First-round talent.</li>
              <li><Tag tag="Solid" /> Likely NHL player, not a star.</li>
            </ul>
          </div>
        </aside>
      </div>
    </div>
  );
}
