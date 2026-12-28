import React, { useEffect, useState } from "react";
import { gmOfficeAction } from "../../services/franchiseService";

/* Deal bar: what this trade does to your playoff chance (backend: services/season_machine.py). */

const ids = (list) => list.filter((a) => a && (a.type === "player" || a.type === "prospect")).map((a) => String(a.playerId || a.player_id || a.id));

export default function DealOdds({ out, back }) {
  const give = ids(out);
  const get = ids(back);
  const key = `${give.join()}|${get.join()}`;
  const [seen, setSeen] = useState(null);
  const [busy, setBusy] = useState(false);
  useEffect(() => { setSeen(null); }, [key]);
  if (!give.length && !get.length) return null;
  const run = async () => {
    setBusy(true);
    try {
      const r = await gmOfficeAction({ action: "machine", give, get });
      setSeen(r?.ok ? r.result.in.map((v) => Math.round(v)) : "off");
    } catch {
      setSeen("off");
    }
    setBusy(false);
  };
  const d = Array.isArray(seen) ? seen[1] - seen[0] : 0;
  return (
    <span className={`kd-dealbar-n kd-odds${d >= 2 ? " is-up" : d <= -2 ? " is-bad" : ""}`} role="status">
      <em>Playoff chance</em>
      {Array.isArray(seen) ? <b>{seen[0]}% → {seen[1]}%</b> : seen ? <b>Not now</b> : <button type="button" disabled={busy} onClick={run} title="Plays the rest of the season 2,000 times with this trade">{busy ? "Testing" : "Test it"}</button>}
    </span>
  );
}
