import DeskButton from "../../components/desks/Desks";
import OfficeButton from "../../components/desks/OfficeButton";
import React from "react";
import PlayerHeadshot from "../../components/PlayerHeadshot";
import { formatFranchiseApiError } from "../../services/api";
import { saveAhlDevelopment, saveAhlLeadership } from "../../services/franchiseService";

const signed = (n) => `${n > 0 ? "+" : n < 0 ? "−" : ""}${Math.abs(n)}%`;
const tone = (n) => (n > 0 ? "is-up" : n < 0 ? "is-down" : "is-flat");
const STYLE_COPY = {
  kids: "Kids grow faster. You lose more games.",
  balanced: "No bonus and no cost.",
  win: "You win more games. Kids grow slower.",
};

/** AHL growth board: who is improving, what drives it, and the choices that change it. */
export default function AhlDevelopment({ data, onSaved, onLines }) {
  const [busy, setBusy] = React.useState(false);
  const [error, setError] = React.useState("");
  const dev = data?.development;
  const room = data?.room;
  if (!dev || !room) {
    return (
      <div className="agd"><section className="agd-card"><div className="agd-empty">
        <p>Player growth isn't available yet. Restart the game server, then open this screen again.</p>
        <button type="button" className="agd-spot" onClick={onLines}><b>Go to AHL lines</b></button>
      </div></section></div>
    );
  }

  const run = async (call) => {
    if (busy) return;
    setBusy(true);
    setError("");
    try {
      onSaved(await call());
    } catch (e) {
      setError(formatFranchiseApiError(e));
    } finally {
      setBusy(false);
    }
  };
  const roster = [...(data.roster || [])].sort((a, b) => (b.leadership || 0) - (a.leadership || 0));
  const alts = room.alternate_ids || [];
  const pickLeader = (slot, id) => run(() => {
    if (slot === "C") return saveAhlLeadership({ captain_id: id, alternate_ids: alts.filter((x) => x !== id) });
    const next = [alts[0] || "", alts[1] || ""];
    next[slot] = id;
    return saveAhlLeadership({ captain_id: room.captain_id, alternate_ids: next.filter(Boolean) });
  });
  const roomPct = room.growth_room_pct || 0;
  const leaderRow = (slot, label, value) => <label className="agd-leader" key={label}>
    <span>{label}</span>
    <select disabled={busy} value={value || ""} onChange={(e) => pickLeader(slot, e.target.value)}>
      {slot === "C" ? null : <option value="">Nobody</option>}
      {roster.filter((p) => p.id === value || slot === "C" || (p.id !== room.captain_id && !alts.includes(p.id))).map((p) => <option key={p.id} value={p.id}>{p.name}, leadership {p.leadership}</option>)}
    </select>
  </label>;

  return <section className="agd" aria-label="AHL player growth" aria-busy={busy}>
    {error ? <p className="agd-error" role="alert">{error}</p> : null}
    <div className="agd-main">
      <header>
        <h2>Who's growing</h2>
        <p>Players 23 or under with room to improve</p>
      </header>
      {dev.kids.length ? <ul className="agd-kids">
        {dev.kids.map((k) => <li key={k.id}>
          <span className="agd-face"><PlayerHeadshot player={k} size="md" /></span>
          <div className="agd-who">
            <strong>{k.name}</strong>
            <small>{k.pos}, age {k.age}</small>
            <small>Rated <b>{k.ovr}</b>, could reach <b>{k.pot}</b></small>
          </div>
          <div className="agd-spot">
            <span>Plays</span>
            <button type="button" onClick={onLines} title="Change his spot in Lines">{k.injured ? "Injured" : k.spot}{k.pos !== "G" && k.minutes && !k.injured ? <small>{k.minutes} min</small> : null}</button>
          </div>
          <label className="agd-mentor">
            <span>Mentor</span>
            <select disabled={busy || !dev.mentors.length} value={k.mentor_id} onChange={(e) => run(() => saveAhlDevelopment({ kid_id: k.id, mentor_id: e.target.value }))}>
              <option value="">{dev.mentors.length ? "Nobody" : "No veterans here"}</option>
              {dev.mentors.map((m) => <option key={m.id} value={m.id} disabled={m.id !== k.mentor_id && m.kids >= dev.max_kids}>
                {m.name}, leadership {m.leadership}{m.id !== k.mentor_id && m.kids >= dev.max_kids ? " (full)" : ""}
              </option>)}
            </select>
          </label>
          <div className={`agd-growth ${tone(k.growth_pct)}`}>
            <b>{signed(k.growth_pct)}</b>
            <span>growth</span>
          </div>
          <p className="agd-why">{k.reasons.map((r) => <span key={r.label} className={tone(r.pct)}>{r.label} {signed(r.pct)}</span>)}</p>
        </li>)}
      </ul> : <p className="agd-empty">Nobody on your AHL team is still growing. Send down or sign players 23 or under to develop them here.</p>}
    </div>
    <aside className="agd-side">
      <section>
        <h2>Your plan</h2>
        <div className="dsk-row"><DeskButton name="ladder">Call-up order</DeskButton><OfficeButton tabs={["rookies"]}>Rookie tournament</OfficeButton></div>
        <div className="agd-plans" role="group" aria-label="AHL team plan">
          {dev.styles.map((s) => <button type="button" key={s.id} disabled={busy} aria-pressed={dev.style === s.id} className={dev.style === s.id ? "is-on" : ""} onClick={() => run(() => saveAhlDevelopment({ style: s.id }))}>
            <b>{s.label}</b><span>{STYLE_COPY[s.id]}</span>
          </button>)}
        </div>
      </section>
      <section>
        <h2>Locker room leaders</h2>
        <p className={`agd-room ${tone(roomPct)}`}><b>{signed(roomPct)}</b><span>{roomPct > 0 ? "Good leaders help every kid grow" : roomPct < 0 ? "Weak leaders slow every kid down" : "Your leaders make no difference yet"}</span></p>
        {leaderRow("C", "Captain", room.captain_id)}
        {leaderRow(0, "Alternate", alts[0])}
        {leaderRow(1, "Alternate ", alts[1])}
        <p className="agd-tip">A kid who plays on a line with one of them grows {signed(room.growth_with_leader_pct - roomPct)} more.</p>
      </section>
    </aside>
  </section>;
}
