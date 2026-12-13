// Shared table cells: player and team identity, OVR badge, small cards.
import PlayerHeadshot from "../../components/PlayerHeadshot";
import { TeamIdentityTag } from "../../components/teamIdentity/TeamIdentity";
import { getOverallDrop, getOverallModifierBadge, getOverallTooltip } from "../../utils/playerOverall";
import { getPlayerTeamLogoSrc, getTeamLogoSrc } from "../../utils/teamLogos";
import { getPlayerOverall, getPlayerTeamLabel } from "./data";
import { firstPresent, getPositionFullName, normalizePosition, pickString, playerName } from "./format";

export function stopRowAction(event, callback) {
  event.preventDefault();
  event.stopPropagation();
  callback();
}

export function PlayerRowActions({
  player,
  isPinned,
  onTogglePin,
  onCompare,
}) {
  return (
    <div className="scn-rowbtns">
      <button
        type="button"
        className={`scn-rowbtn${isPinned ? " is-on" : ""}`}
        title={isPinned ? "Unpin player" : "Pin player"}
        aria-label={isPinned ? "Unpin player" : "Pin player"}
        onClick={(event) => stopRowAction(event, onTogglePin)}
      >
        {isPinned ? "★" : "☆"}
      </button>
      <button
        type="button"
        className="scn-rowbtn is-compare"
        title="Compare player"
        aria-label="Compare player"
        onClick={(event) => stopRowAction(event, onCompare)}
      >
        ⇄ Compare
      </button>
    </div>
  );
}

export function DrawerMetric({ label, value }) {
  return (
    <div>
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

/* =========================================================
   SMALL REUSABLE COMPONENTS
========================================================= */

export function StatCard({ label, value, sub, rank, tone = "", warning = "" }) {
  return (
    <article className={`sc-stat-card ${tone ? `is-${tone}` : ""} ${warning ? "has-warning" : ""}`}>
      <span>{label}</span>
      <strong>{value}</strong>
      {rank ? <b>{rank}</b> : null}
      {sub ? <em>{sub}</em> : null}
      {warning ? <i>{warning}</i> : null}
    </article>
  );
}

export function Section({ eyebrow, title, right, children, className = "" }) {
  return (
    <section className={`sc-section ${className}`}>
      <header className="sc-section-head">
        <div>
          {eyebrow ? <p>{eyebrow}</p> : null}
          <h2>{title}</h2>
        </div>
        {right ? <div className="sc-section-right">{right}</div> : null}
      </header>

      <div className="sc-section-body">
        {children}
      </div>
    </section>
  );
}

export function Pill({ children, tone = "" }) {
  return (
    <span className={`sc-pill ${tone ? `is-${tone}` : ""}`}>
      {children}
    </span>
  );
}

export function PlayerAvatar({
  player,
  small = false,
  large = false,
  teams = [],
  franchiseState = null,
}) {
  const pos = normalizePosition(firstPresent(player?.position, player?.pos, "F"));
  const logoSrc =
    player?.team_logo_src ||
    getPlayerTeamLogoSrc(player, teams, franchiseState || undefined);
  const portraitSize = large ? "96px" : small ? "52px" : "72px";

  return (
    <div
      className={`sc-avatar sc-avatar--headshot ${small ? "is-small" : ""} ${large ? "is-large" : ""}`}
      title={playerName(player)}
    >
      <PlayerHeadshot
        player={{ ...player, position: player?.position || player?.pos || pos }}
        size={small ? "sm" : large ? "xl" : "lg"}
        className="sc-avatar-player-headshot"
        style={{ "--size": portraitSize }}
        preferPhoto
      />
      {logoSrc ? (
        <i className="sc-avatar-team-logo" title={String(player?.team_name || player?.team_id || player?.team || "")}>
          <img src={logoSrc} alt="" />
        </i>
      ) : null}
    </div>
  );
}

function ovrTier(value) {
  const v = Number(value) || 0;
  if (v >= 95) return "elite";
  if (v >= 90) return "star";
  if (v >= 85) return "top";
  if (v >= 80) return "solid";
  if (v >= 72) return "depth";
  return "low";
}

/** One OVR look everywhere in Stats Central: tier-coloured number with an OVR label. */
export function OvrBadge({ value, note = "", title = "", label = true }) {
  const v = Math.round(Number(value) || 0);
  if (!v) return <span className="scn-ovr is-none">—</span>;
  return (
    <span
      className={`scn-ovr is-${ovrTier(v)}`}
      title={title || `Overall rating ${v}`}
      aria-label={title || `Overall rating ${v}`}
    >
      <b>{v}</b>
      {label ? <small>OVR</small> : null}
      {note ? <i>{note}</i> : null}
    </span>
  );
}

export function PlayerNameCell({
  player,
  teams = [],
  franchiseState = null,
  showOvr = true,
  sub = null,
}) {
  const logoSrc =
    player?.team_logo_src ||
    getPlayerTeamLogoSrc(
      player,
      teams,
      franchiseState || undefined
    );

  const overall = getPlayerOverall(player);
  const overallDrop = getOverallDrop(player);
  const position = normalizePosition(
    firstPresent(player?.position, player?.pos, "F")
  );
  const positionLabel = getPositionFullName(position);
  const jersey = firstPresent(player?.jersey_number, player?.number, player?.sweater);
  const teamLabel = getPlayerTeamLabel(player);
  const modifier = getOverallModifierBadge(player);
  const posGroup = position === "G" ? "g" : position === "D" ? "d" : "f";
  const metaParts = sub != null
    ? [sub].filter(Boolean)
    : [teamLabel && teamLabel !== "—" ? teamLabel : null, jersey ? `#${jersey}` : null].filter(Boolean);

  return (
    <div className="scn-pcell">
      <div className="scn-pcell__face" title={teamLabel}>
        <PlayerHeadshot
          player={{ ...player, position: player?.position || player?.pos || position }}
          size="md"
          className="scn-pcell__shot"
          style={{ "--size": "var(--scn-face, 56px)" }}
          showFlag={false}
          preferPhoto
        />
        {logoSrc ? (
          <i className="scn-pcell__logo">
            <img src={logoSrc} alt="" />
          </i>
        ) : null}
      </div>

      <div className="scn-pcell__copy">
        <span className="scn-pcell__line">
          <strong>{player?.name || "Unknown Player"}</strong>
          {showOvr && overall > 0 ? (
            <OvrBadge
              value={overall}
              title={getOverallTooltip(player)}
              note={modifier || (overallDrop >= 1 ? `↓${overallDrop}` : "")}
            />
          ) : null}
        </span>
        <span className="scn-pcell__meta">
          <em className={`scn-pos is-${posGroup}`} title={positionLabel}>{positionLabel}</em>
          {metaParts.map((part, index) => (
            <small key={index}>{part}</small>
          ))}
        </span>
      </div>
    </div>
  );
}

export function teamDisplayLabel(team) {
  const abbrev = pickString(team?.abbrev, team?.team_abbrev, team?.team_abbr);
  const name = String(team?.name || team?.team_name || "").trim();
  if (name && !/^\d+$/.test(name)) return name;
  return abbrev || String(team?.team_id || team?.id || "Team");
}

export function TeamLogoMark({ team, size = "small" }) {
  const logoSrc = team?.team_logo_src || getTeamLogoSrc(team);
  const label = teamDisplayLabel(team);
  const abbrev = pickString(
    team?.abbrev,
    team?.team_abbrev,
    team?.team_abbr,
    team?.team_id
  );

  const sizeClass =
    size === "large"
      ? "is-large"
      : size === "table"
        ? "is-table"
        : "is-small";

  if (logoSrc) {
    return (
      <div
        className={`sc-team-logo-mark sc-team-logo-mark--logo ${sizeClass}`}
        title={label}
      >
        <img src={logoSrc} alt="" />
      </div>
    );
  }

  return (
    <div
      className={`sc-team-logo-mark sc-team-logo-mark--fallback ${sizeClass}`}
      title={label}
    >
      {String(abbrev || "TM")
        .slice(0, 3)
        .toUpperCase()}
    </div>
  );
}

// One line per club. Tactical identity lives in the team profile, not every row.
export function TeamNameCell({
  team,
  isUser = false,
  showIdentity = false,
}) {
  const label = teamDisplayLabel(team);

  return (
    <div
      className={`sc-name-cell sc-team-name-cell ${
        isUser ? "is-user-team" : ""
      }`}
      title={team?.division ? `${team.division}${team?.conference ? ` · ${team.conference}` : ""}` : undefined}
    >
      <TeamLogoMark team={team} size="table" />
      <strong>{label}</strong>
      {showIdentity ? (
        <TeamIdentityTag
          teamId={team?.team_id ?? team?.id}
          abbr={team?.team_abbrev || team?.abbrev}
          name={label}
          compact
        />
      ) : null}
    </div>
  );
}

export function SkaterStatCell({ value, sub = "", tone = "", title = "" }) {
  return (
    <div className={`sc-skater-stat ${tone ? `is-${tone}` : ""}`} title={title || undefined}>
      <strong>{value}</strong>
      {sub ? <span>{sub}</span> : null}
    </div>
  );
}
