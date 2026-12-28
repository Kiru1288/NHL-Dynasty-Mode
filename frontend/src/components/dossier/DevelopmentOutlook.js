import React, { useEffect, useState } from "react";
import { getPlayerDevelopmentOutlook } from "../../services/franchiseService";
import "./PlayerFile.css";

/** What next season's growth should look like, and each thing pushing it up or down. */
export default function DevelopmentOutlook({ playerId }) {
  const [data, setData] = useState(null);
  useEffect(() => {
    let live = true;
    setData(null);
    if (!playerId) return undefined;
    getPlayerDevelopmentOutlook(playerId)
      .then((d) => live && setData(d))
      .catch(() => live && setData(null));
    return () => { live = false; };
  }, [playerId]);
  if (!data?.ok) return null;
  const signed = (v) => `${Number(v) > 0 ? "+" : ""}${Number(v).toFixed(1)}`;
  const up = Number(data.expected) > 0.05;
  const down = Number(data.expected) < -0.05;
  return (
    <section className="dk pf-outlook">
      <header className="pf-head"><h3>Next season</h3></header>
      <p className="pf-outlook__call">
        <strong className={up ? "is-up" : down ? "is-down" : ""}>{signed(data.expected)} OVR</strong>
        <span>{data.range_low === data.range_high ? "expected" : `expected, somewhere from ${signed(data.range_low)} to ${signed(data.range_high)}`}</span>
      </p>
      <ul>
        {(data.levers || []).map((l) => (
          <li key={l.key} className={l.tone === "good" ? "is-up" : l.tone === "bad" ? "is-down" : ""}>
            <b>{l.label}</b><strong>{l.value}</strong><small>{l.effect}</small>
          </li>
        ))}
      </ul>
    </section>
  );
}
