import React from "react";
import { crestToSvgString } from "../legacy/crest";
import { getMainCrestSrc, resolveFranchiseTeamLogo } from "../../utils/teamLogos";

const made = new WeakMap();

/** The mark a club wears tonight: the crest drawn in Franchise Identity if there is one, otherwise its usual logo. */
export function teamLogoSrc(team) {
  if (!team) return null;
  const crest = team.look?.crest;
  if (crest?.layers?.length) {
    if (!made.has(crest)) {
      let src = null;
      try {
        src = `data:image/svg+xml;charset=utf-8,${encodeURIComponent(crestToSvgString(crest, 384))}`;
      } catch {
        src = null;
      }
      made.set(crest, src);
    }
    if (made.get(crest)) return made.get(crest);
  }
  return getMainCrestSrc(team) || resolveFranchiseTeamLogo(team, team.name) || null;
}

export default function TeamMark({ team, size = 40, className = "" }) {
  const src = teamLogoSrc(team);
  return src ? (
    <img className={`lg-mark ${className}`} src={src} alt={team?.name || team?.abbr || ""} width={size} height={size} draggable="false" />
  ) : (
    <span className={`lg-mark is-text ${className}`} style={{ width: size, height: size }}>
      {team?.abbr || "?"}
    </span>
  );
}
