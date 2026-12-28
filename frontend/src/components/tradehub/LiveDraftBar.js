import React from "react";
import { TeamLogo } from "../kit";
import "./LiveDraftBar.css";

const list = (picks) => (picks.length > 5 ? `${picks.slice(0, 5).map((n) => `#${n}`).join(", ")} and ${picks.length - 5} more` : picks.map((n) => `#${n}`).join(", "));

/** The draft keeps running while you deal: same clock and same pick numbers as the draft floor. */
export default function LiveDraftBar({ draft, onBack }) {
  const now = draft.on_clock || {};
  const wait = draft.picks_until_user;
  return (
    <section className="dk ldb" aria-label="Draft in progress">
      <div className="ldb__clock">
        <b>#{draft.overall_pick}</b>
        <TeamLogo team={now.team} />
        <span>
          <strong>{now.user ? "You are on the clock" : `${now.team} on the clock`}</strong>
          <small>Round {draft.round}, pick {draft.overall_pick} of {draft.total_picks}</small>
        </span>
      </div>
      <div className="ldb__next" aria-label="Up next">
        {(draft.up_next || []).map((r) => <span key={r.overall_pick} className={r.user ? "is-you" : ""}><TeamLogo team={r.team} />#{r.overall_pick}</span>)}
      </div>
      <div className="ldb__you">
        {draft.user_picks?.length ? <>Your picks: {list(draft.user_picks)}<br /><small>{wait ? `${wait} ${wait === 1 ? "pick" : "picks"} until you're up` : "It's your turn"}</small></> : "You have no picks left"}
      </div>
      <button type="button" className="dk-btn" onClick={onBack}>Back to the draft</button>
    </section>
  );
}
