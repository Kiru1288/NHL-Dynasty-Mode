import React, { useMemo } from "react";
import PlayerHeadshot from "./PlayerHeadshot";

/** A small square face for a list or a header. p = any row with a player's id and name. */
export default function PlayerFace({ p = {}, size = 44, className = "" }) {
  const id = p.prospect_id || p.player_id || p.id;
  const name = p.prospect_name || p.name || [p.firstName, p.lastName].filter(Boolean).join(" ");
  const age = p.age;
  const url = p.nhl_headshot_url || p.headshotUrl || "";
  const player = useMemo(() => ({ id, player_id: id, name, age, nhl_headshot_url: url, avatar_seed: p.avatar_seed, nationality: p.nationality || p.country }), [id, name, age, url, p.avatar_seed, p.nationality, p.country]);
  return <span className={`pface ${className}`} style={{ "--pface": `${size}px` }} aria-hidden="true"><PlayerHeadshot player={player} size="sm" showFlag={false} /></span>;
}
