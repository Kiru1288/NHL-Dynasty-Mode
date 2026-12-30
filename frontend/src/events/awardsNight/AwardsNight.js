import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import PlayerHeadshot from "../../components/PlayerHeadshot";
import { bigMoment } from "../../components/figure/moments";
import { pickHeadshotIdentityFields } from "../../utils/playerHeadshots";
import {
  buildAwardsCeremonySlides,
  collectPlayerRows,
  countCalculationFallbackAwards,
  listAwardsMissingFinalists,
  normalizeAwardsPayload,
} from "./awardHelpers";

/*
 * Awards Night is three screens, and the player sets the pace:
 *   open    - who is up from your club, and the trophies on tonight's show
 *   stage   - one trophy: compare three finalists, then show the winner and why
 *   results - every award on one board, with the full story of the selected one
 * Only the six major trophies (plus any award your club is up for) take the stage.
 */
const VIEW = { OPEN: "open", STAGE: "stage", RESULTS: "results" };

const SHOW_ORDER = ["calder", "selke", "vezina", "norris", "conn_smythe", "hart"];

// What each award is for, in as few words as possible.
const MEANING = {
  hart: "Most valuable player",
  norris: "Best defenceman",
  vezina: "Best goaltender",
  calder: "Best rookie",
  selke: "Best defensive forward",
  conn_smythe: "Playoff MVP",
  rocket: "Most goals",
  art_ross: "Most points",
  lady_byng: "Skill and sportsmanship",
  jennings: "Fewest goals against",
  ted_lindsay: "MVP, voted by the players",
  masterton: "Perseverance",
  messier: "Best leader",
  jack_adams: "Best coach",
  gm_of_the_year: "Best general manager",
  presidents: "Best regular-season record",
  stanley: "Playoff champions",
  all_star_1: "Best six players of the season",
  all_star_2: "Next best six",
};

// The trophies' everyday names.
const PLAIN_NAME = {
  hart: "Hart Trophy",
  norris: "Norris Trophy",
  vezina: "Vezina Trophy",
  calder: "Calder Trophy",
  selke: "Selke Trophy",
  conn_smythe: "Conn Smythe Trophy",
  lady_byng: "Lady Byng Trophy",
  jennings: "Jennings Trophy",
  masterton: "Masterton Trophy",
  messier: "Messier Award",
  all_star_1: "First All-Star Team",
  all_star_2: "Second All-Star Team",
};

const PLACEHOLDERS = new Set(["", "?", "—", "–", "-", "N/A", "n/a", "NaN", "null", "undefined"]);
const DEBUG_TEXT = /fallback|documented|missing advanced|calculated with/i;

/* ─────────────── pure helpers ─────────────── */

function safeArray(value) {
  return Array.isArray(value) ? value : [];
}

function toNum(value) {
  if (value === null || value === undefined || value === "") return null;
  const n = Number(value);
  return Number.isFinite(n) ? n : null;
}

function seasonLabel(franchiseState) {
  const y = franchiseState?.season_year || franchiseState?.seasonYear;
  return y ? `${y}–${Number(y) + 1}` : "";
}

function formatPoints(n) {
  return Number.isInteger(n) ? String(n) : n.toFixed(1);
}

function formatStat(value, fmt) {
  if (value === null || value === undefined) return null;
  if (typeof value === "string") {
    const s = value.trim();
    if (PLACEHOLDERS.has(s)) return null;
    if (!Number.isFinite(Number(s))) return s;
  }
  const n = Number(value);
  if (!Number.isFinite(n)) return null;
  switch (fmt) {
    case "sv3":
      return n.toFixed(3).replace(/^0(?=\.)/, "");
    case "pct1":
      return `${(Math.abs(n) <= 1 ? n * 100 : n).toFixed(1)}%`;
    case "dec2":
      return n.toFixed(2);
    case "signed":
      return `${n > 0 ? "+" : ""}${Math.round(n)}`;
    case "toi": {
      let m = Math.floor(n);
      let s = Math.round((n - m) * 60);
      if (s === 60) {
        m += 1;
        s = 0;
      }
      return `${m}:${String(s).padStart(2, "0")}`;
    }
    case "int":
      return String(Math.round(n));
    default:
      return typeof value === "string" ? value.trim() : String(n);
  }
}

function cleanLines(lines) {
  const seen = new Set();
  return safeArray(lines)
    .map((line) => (typeof line === "string" ? line.trim() : ""))
    .filter((line) => line && !DEBUG_TEXT.test(line) && !seen.has(line) && seen.add(line));
}

function slideEvidence(slide) {
  return (
    slide?.evidence ||
    slide?.award?.evidence ||
    slide?.award?.result?.evidence ||
    slide?.raw?.evidence ||
    null
  );
}

function isTeamSlide(slide) {
  return slide?.slideKind === "team" || slide?.awardKind === "team";
}

function isRosterSlide(slide) {
  return slide?.slideKind === "roster";
}

function isCupSlide(slide) {
  return /stanley/i.test(`${slide?.awardKey || ""} ${slide?.awardLabel || ""}`);
}

function cardTeam(card) {
  return card?.teamName || card?.team_name || card?.player?.team_name || card?.player?.teamName || "";
}

function cardLogo(card) {
  return card?.teamLogoSrc || card?.logoSrc || card?.team_logo || card?.player?.teamLogoSrc || null;
}

function cardPosition(card) {
  return card?.position || card?.pos || card?.player?.position || card?.player?.pos || "";
}

function winnerLogo(slide) {
  return slide?.winnerTeamLogoSrc || slide?.winnerLogoSrc || null;
}

function isWinnerCard(card, slide) {
  return Boolean(card?.isWinner) || Boolean(card?.label && card.label === slide?.winnerLabel);
}

function lastName(label = "") {
  const parts = String(label).trim().split(/\s+/);
  return parts[parts.length - 1] || "";
}

function slideFinalists(slide) {
  const cards = slide?.finalistCards?.length ? slide.finalistCards : slide?.candidateCards;
  // Top three by finish, then shown alphabetically — finish order would put the winner first.
  return safeArray(cards)
    .slice(0, 3)
    .sort(
      (a, b) =>
        lastName(a?.label).localeCompare(lastName(b?.label)) ||
        String(a?.label || "").localeCompare(String(b?.label || ""))
    );
}

/* evidence → rows (no placeholders ever rendered) */

function statRows(line) {
  return safeArray(line)
    .map((stat) => {
      const value = formatStat(stat?.value, stat?.fmt);
      return value && stat?.label ? { key: stat.key || stat.label, label: stat.label, value } : null;
    })
    .filter(Boolean);
}

function legacyStatRows(cards) {
  return safeArray(cards)
    .map((stat) => {
      const value = formatStat(stat?.value, stat?.fmt);
      if (!value || !stat?.label) return null;
      return { key: stat.label, label: stat.label, value: `${value}${stat.suffix || ""}` };
    })
    .filter(Boolean);
}

function evidenceFor(card, ev) {
  const list = safeArray(ev?.finalists);
  if (!list.length || !card) return null;
  const id = String(card?.player?.id ?? card?.player?.player_id ?? card?.entityId ?? card?.entity_id ?? "");
  return (
    list.find((f) => (id && String(f?.entity_id) === id) || (f?.name && f.name === card.label)) || null
  );
}

function finalistStatRows(card, ev) {
  const fromEvidence = statRows(evidenceFor(card, ev)?.stat_line);
  if (fromEvidence.length) return fromEvidence;
  const own = statRows(card?.statLine || card?.stat_line);
  if (own.length) return own;
  return legacyStatRows(card?.statCards);
}

function winnerStatRows(slide, ev) {
  const fromEvidence = statRows(ev?.winner?.stat_line);
  return fromEvidence.length ? fromEvidence : legacyStatRows(slide?.statCards);
}

function rosterSlotsFor(slide, ev) {
  const slots = safeArray(slide?.rosterSlots);
  const playerFor = (name) => slots.find((s) => s?.label === name)?.player || null;
  const fromEvidence = safeArray(ev?.selections).map((s) => ({
    slot: s?.slot,
    label: s?.name || s?.label,
    teamName: s?.team_name || s?.teamName,
    player: playerFor(s?.name || s?.label),
  }));
  return fromEvidence.length ? fromEvidence : slots;
}

/* headshots: award candidates are stubs — resolve the full roster player */

function buildPlayerIndex(franchiseState) {
  const index = new Map();
  const add = (player, team) => {
    if (!player || typeof player !== "object") return;
    const merged =
      team && player.team_id == null ? { ...player, team_id: team.team_id ?? team.id } : player;
    const id = player.id ?? player.player_id ?? player.playerId;
    if (id !== null && id !== undefined) index.set(String(id), merged);
    const name = player.name || [player.first_name, player.last_name].filter(Boolean).join(" ");
    if (name) index.set(`name:${String(name).trim().toLowerCase()}`, merged);
  };
  const visitTeam = (team) => {
    if (!team || typeof team !== "object") return;
    [team.roster, team.players, team.nhl_roster, team.active_roster].forEach((list) =>
      safeArray(list).forEach((player) => add(player, team))
    );
  };
  const visit = (source, fn) => {
    if (Array.isArray(source)) source.forEach((item) => fn(item));
    else if (source && typeof source === "object") Object.values(source).forEach((item) => fn(item));
  };
  [
    franchiseState?.teams,
    franchiseState?.league?.teams,
    franchiseState?.nhl_teams,
    franchiseState?.all_teams,
  ].forEach((source) => visit(source, visitTeam));
  [franchiseState?.players, franchiseState?.player_index].forEach((source) =>
    visit(source, (player) => add(player, null))
  );
  collectPlayerRows(franchiseState).forEach((player) => add(player, null));
  return index;
}

function lookupPlayer(player, index, label) {
  const id = player?.id ?? player?.player_id ?? player?.playerId;
  if (id !== null && id !== undefined && index.has(String(id))) return index.get(String(id));
  const name = String(label || player?.name || "").trim().toLowerCase();
  return name && index.has(`name:${name}`) ? index.get(`name:${name}`) : null;
}

function resolvePlayer(player, index, label) {
  const full = lookupPlayer(player, index, label);
  if (full && player) {
    // Award rows carry the backend headshot identity (NHL id, NHL headshot URL,
    // portrait seed). Lean roster rows often lack it, so the award row wins.
    return {
      ...player,
      ...full,
      ...pickHeadshotIdentityFields(full),
      ...pickHeadshotIdentityFields(player),
    };
  }
  return full || player || null;
}

/* ─────────────── season lines (real stats from the award rows) ─────────────── */

const SKATER_POS = /^(C|LW|RW|W|F|D|LD|RD)$/;

function rawRow(card) {
  const p = card?.player;
  return p && typeof p === "object" ? p : card || {};
}

function rowPos(card) {
  return String(cardPosition(card) || rawRow(card)?.position || "").toUpperCase();
}

function numOf(row, ...keys) {
  for (const k of keys) {
    const v = toNum(row?.[k]);
    if (v !== null) return v;
  }
  return null;
}

function isGoalieCard(card) {
  const pos = rowPos(card);
  if (pos === "G") return true;
  const r = rawRow(card);
  return !pos && numOf(r, "sv_pct") !== null && numOf(r, "w", "wins") !== null;
}

function isSkaterCard(card) {
  return SKATER_POS.test(rowPos(card));
}

const POS_NAME = { C: "Centre", LW: "Left wing", RW: "Right wing", W: "Wing", F: "Forward", D: "Defence", LD: "Defence", RD: "Defence", G: "Goaltender" };

// The four numbers that decide each trophy, most important first.
const SKATER_LINE = ["pts", "g", "a", "pm"];
const LINE_BY_AWARD = {
  norris: ["pts", "toi", "blk", "pm"],
  selke: ["pm", "blk", "tk", "pts"],
  rocket: ["g", "sog", "a", "pts"],
  lady_byng: ["pts", "pim", "g", "a"],
};

const STAT_DEFS = {
  g: ["Goals", "int", ["g", "goals"]],
  a: ["Assists", "int", ["a", "assists"]],
  pts: ["Points", "int", ["pts", "points"]],
  pm: ["Plus-minus", "signed", ["plus_minus", "pm"]],
  toi: ["Ice time", "toi", ["toi_pg"]],
  blk: ["Blocks", "int", ["blk"]],
  tk: ["Takeaways", "int", ["takeaways"]],
  sog: ["Shots", "int", ["sog"]],
  pim: ["Penalty min", "int", ["pim"]],
  sv: ["Save %", "sv3", ["sv_pct", "save_pct"]],
  gaa: ["Goals against", "dec2", ["gaa"]],
  so: ["Shutouts", "int", ["so", "shutouts"]],
};
const LOWER_IS_BETTER = new Set(["pim", "gaa"]);

/** Season line straight from the award candidate row. `num` lets finalists be compared. */
function seasonLine(card, awardKey) {
  const r = rawRow(card);
  const stat = (key) => {
    const [label, fmt, fields] = STAT_DEFS[key];
    const num = numOf(r, ...fields);
    const value = formatStat(num, fmt);
    return value ? { key, label, value, num } : null;
  };
  if (isGoalieCard(card)) {
    const w = numOf(r, "w", "wins");
    const record =
      w === null
        ? null
        : { key: "rec", label: "Record", value: [w, numOf(r, "l", "losses") ?? 0, numOf(r, "otl") ?? 0].join("-"), num: w };
    return [stat("sv"), stat("gaa"), record, stat("so")].filter(Boolean);
  }
  if (isSkaterCard(card) || (numOf(r, "pts", "points") || 0) > 0) {
    const wanted = LINE_BY_AWARD[awardKey] || SKATER_LINE;
    return [...new Set([...wanted, ...SKATER_LINE])].map(stat).filter(Boolean).slice(0, 4);
  }
  const value = formatStat(card?.displayValue ?? r?.display_value);
  return value ? [{ key: "dv", label: r?.display_metric || card?.displayMetric || "Score", value, num: toNum(value) }] : [];
}

function lineFor(card, slide, ev) {
  const own = seasonLine(card, slide?.awardKey);
  return own.length ? own : finalistStatRows(card, ev).slice(0, 4);
}

/** Best value per stat across the finalists, so the leader in each can be marked. */
function bestByStat(lines) {
  const best = {};
  const keys = new Set(lines.flat().map((s) => s.key));
  keys.forEach((key) => {
    const nums = lines.map((line) => line.find((s) => s.key === key)?.num).filter((n) => Number.isFinite(n));
    if (nums.length < 2 || new Set(nums).size < 2) return;
    best[key] = LOWER_IS_BETTER.has(key) ? Math.min(...nums) : Math.max(...nums);
  });
  return best;
}

function isUserCard(card, userTeam) {
  if (!card || !userTeam) return false;
  const name = cardTeam(card);
  if (userTeam.name && name && name === userTeam.name) return true;
  const tid = rawRow(card)?.team_id;
  return Boolean(userTeam.id && tid !== undefined && tid !== null && String(tid) === String(userTeam.id));
}

function posLine(card, player) {
  const pos = rowPos(card) || String(player?.position || "").toUpperCase();
  const age = numOf(rawRow(card), "age") ?? numOf(player, "age");
  return [POS_NAME[pos] || pos, age ? `age ${age}` : ""].filter(Boolean).join(" · ");
}

function meaningOf(slide) {
  return MEANING[slide?.awardKey] || slide?.stageLine || "";
}

function plainName(slide) {
  return PLAIN_NAME[slide?.awardKey] || String(slide?.awardLabel || "");
}

// Coaches, GMs and clubs have no player photo: show the club's logo instead.
function usesLogo(slide) {
  return isTeamSlide(slide) || slide?.awardKey === "jack_adams" || slide?.awardKey === "gm_of_the_year";
}

function winnerCards(slide) {
  const cards = slide?.candidateCards?.length ? slide.candidateCards : slide?.finalistCards;
  return safeArray(cards).filter((card) => isWinnerCard(card, slide));
}

/** One of yours won it: he lifts the trophy. Team and roster awards stay on the page. */
function cheerWinner(slide, userTeam) {
  if (isTeamSlide(slide) || !wonByClub(slide, userTeam)) return;
  const card = winnerCards(slide)[0];
  const id = card?.player?.id ?? card?.player?.player_id ?? card?.entityId ?? card?.entity_id;
  if (id) bigMoment("award", id, { title: slide.awardLabel });
}

function wonByClub(slide, userTeam) {
  if (!userTeam?.name || isRosterSlide(slide)) return false;
  return slide.winnerTeamName === userTeam.name || (isTeamSlide(slide) && slide.winnerLabel === userTeam.name);
}

/** The reasons, minus lines that only repeat the ranking table or the club's record. */
function reasonsFor(slide, ev) {
  const lines = cleanLines(safeArray(ev?.why).length ? ev.why : slide?.whyTheyWon);
  const useful = lines.filter((line) => !/^award score/i.test(line));
  return (useful.length ? useful : lines).slice(0, 2);
}

/** Final ranking, best first. Rows reuse the candidate cards because those carry the real photos. */
function rankingFor(slide, ev) {
  const cards = safeArray(slide?.candidateCards?.length ? slide.candidateCards : slide?.finalistCards);
  const table = safeArray(ev?.voting_table).filter((r) => r?.name);
  if (table.length > 1) {
    const isScored = table.some((r) => toNum(r.points) !== null);
    return table.slice(0, 5).map((r, i) => {
      const card = cards.find((c) => c.label === r.name) || null;
      return {
        rank: toNum(r.rank) ?? i + 1,
        name: r.name,
        team: r.team_name || cardTeam(card) || r.team_abbr || "",
        logo: cardLogo(card),
        player: card?.player || { ...r, player_id: r.player_id ?? r.entity_id },
        value: isScored ? formatPoints(toNum(r.points) ?? 0) : formatStat(r.value) || "",
        won: Boolean(r.is_winner),
      };
    });
  }
  if (cards.length < 2) return [];
  return [...cards]
    .sort((a, b) => (toNum(a?.rank) ?? 99) - (toNum(b?.rank) ?? 99))
    .slice(0, 5)
    .map((card, i) => ({
      rank: toNum(card.rank) ?? i + 1,
      name: card.label,
      team: isTeamSlide(slide) ? "" : cardTeam(card),
      logo: cardLogo(card),
      player: card.player,
      value: isTeamSlide(slide) ? formatStat(card.stat) || "" : "",
      won: isWinnerCard(card, slide),
    }));
}

/** Says what the ranking's numbers are, so a bare "95.7" never needs guessing. */
function scoreLabelFor(slide, ev) {
  const scored = safeArray(ev?.voting_table).some((r) => toNum(r?.points) !== null);
  if (scored) return safeArray(ev.voting_table).some((r) => toNum(r?.first_place_votes) > 0) ? "Ballot points" : "Award score";
  return isTeamSlide(slide) ? "" : slide?.displayMetric || "";
}

/* ─────────────── small components ─────────────── */

function TeamLogo({ src, className = "" }) {
  if (!src) return null;
  return (
    <span className={`awn-logo ${className}`} aria-hidden="true">
      <img
        src={src}
        alt=""
        onError={(event) => {
          event.currentTarget.style.visibility = "hidden";
        }}
      />
    </span>
  );
}

function Face({ player, logo }) {
  if (!player) return logo ? <TeamLogo src={logo} className="is-face" /> : <span className="awn-face" />;
  return (
    <span className="awn-face">
      <PlayerHeadshot player={player} size="lg" mood="neutral" preferPhoto showFlag={false} />
    </span>
  );
}

function Club({ name, logo }) {
  if (!name) return null;
  return (
    <span className="awn-club">
      <TeamLogo src={logo} />
      <span>{name}</span>
    </span>
  );
}

function Stats({ items, best = {} }) {
  if (!items.length) return null;
  return (
    <dl className="awn-stats">
      {items.map((s) => (
        <div key={s.key} className={best[s.key] !== undefined && s.num === best[s.key] ? "is-best" : ""}>
          <dd>{s.value}</dd>
          <dt>{s.label}</dt>
        </div>
      ))}
    </dl>
  );
}

function Ranking({ rows, scoreLabel, playerIndex, logosOnly }) {
  if (rows.length < 2) return null;
  return (
    <section className="awn-block">
      <h3>
        Final ranking
        {scoreLabel ? <small>{scoreLabel}</small> : null}
      </h3>
      <ol className="awn-ranking">
        {rows.map((r) => (
          <li key={`${r.rank}-${r.name}`} className={r.won ? "is-winner" : ""}>
            <span className="awn-rank">{r.rank}</span>
            <Face player={logosOnly ? null : resolvePlayer(r.player, playerIndex, r.name)} logo={r.logo} />
            <span className="awn-who">
              <b>{r.name}</b>
              {r.team ? <small>{r.team}</small> : null}
            </span>
            <span className="awn-score">{r.value}</span>
          </li>
        ))}
      </ol>
    </section>
  );
}

function Reasons({ lines }) {
  if (!lines.length) return null;
  return (
    <section className="awn-block">
      <h3>Why they won</h3>
      {lines.map((line) => (
        <p key={line}>{line}</p>
      ))}
    </section>
  );
}

/* ─────────────── screen 1: opening ─────────────── */

function Opening({ show, evFor, playerIndex, userTeam, onPick }) {
  const mine = [];
  show.forEach((slide, index) => {
    slideFinalists(slide).forEach((card) => {
      if (isUserCard(card, userTeam)) mine.push({ slide, card, index });
    });
  });
  return (
    <div className={`awn-open${mine.length ? "" : " is-solo"}`}>
      {mine.length ? (
        <section className="awn-mine">
          <h2>
            Your club has {mine.length} finalist{mine.length === 1 ? "" : "s"}
          </h2>
          <div className="awn-mine-list">
            {mine.map(({ slide, card, index }) => (
              <button key={`${slide.id}-${card.label}`} type="button" onClick={() => onPick(index)}>
                <Face player={usesLogo(slide) ? null : resolvePlayer(card.player, playerIndex, card.label)} logo={cardLogo(card)} />
                <span className="awn-who">
                  <b>{card.label}</b>
                  <small>
                    {plainName(slide)}: {meaningOf(slide)}
                  </small>
                </span>
              </button>
            ))}
          </div>
        </section>
      ) : null}
      <section className="awn-tonight">
        <h2>{mine.length ? "Tonight's trophies" : "Tonight's trophies. No finalists from your club."}</h2>
        <div className="awn-cards" style={{ "--awn-cols": show.length > 6 ? 4 : 3 }}>
          {show.map((slide, index) => (
            <button key={slide.id} type="button" className="awn-card" onClick={() => onPick(index)}>
              <span className="awn-card-head">
                <b>{plainName(slide)}</b>
                <small>{meaningOf(slide)}</small>
              </span>
              {slideFinalists(slide).map((card) => {
                const top = lineFor(card, slide, evFor(slide))[0];
                return (
                  <span key={card.label} className={`awn-card-row${isUserCard(card, userTeam) ? " is-mine" : ""}`}>
                    <Face player={usesLogo(slide) ? null : resolvePlayer(card.player, playerIndex, card.label)} logo={cardLogo(card)} />
                    <b>{card.label}</b>
                    {top ? (
                      <span className="awn-card-stat">
                        {top.value} <small>{top.label}</small>
                      </span>
                    ) : null}
                  </span>
                );
              })}
            </button>
          ))}
        </div>
      </section>
    </div>
  );
}

/* ─────────────── screen 2: one trophy on stage ─────────────── */

function PersonCard({ card, slide, line, best, playerIndex, userTeam, winner = false }) {
  const player = usesLogo(slide) ? null : resolvePlayer(card.player, playerIndex, card.label);
  const mine = isUserCard(card, userTeam);
  return (
    <article className={`awn-person${mine ? " is-mine" : ""}${winner ? " is-winner" : ""}`}>
      <div className="awn-photo">
        <Face player={player} logo={cardLogo(card)} />
        {winner ? <span className="awn-tag">Winner</span> : mine ? <span className="awn-tag">Your club</span> : null}
      </div>
      <div className="awn-person-id">
        <h3>{card.label}</h3>
        <Club name={cardTeam(card)} logo={cardLogo(card)} />
        <span className="awn-meta">{posLine(card, player)}</span>
      </div>
      <Stats items={line} best={best} />
    </article>
  );
}

function Stage({ slide, ev, revealed, playerIndex, userTeam }) {
  const finalists = slideFinalists(slide);
  const winner = finalists.find((card) => isWinnerCard(card, slide)) || winnerCards(slide)[0];
  if (revealed && winner) {
    return (
      <div className="awn-winner">
        <PersonCard card={winner} slide={slide} line={lineFor(winner, slide, ev)} playerIndex={playerIndex} userTeam={userTeam} winner />
        <div className="awn-why">
          <Reasons lines={reasonsFor(slide, ev)} />
          <Ranking rows={rankingFor(slide, ev)} scoreLabel={scoreLabelFor(slide, ev)} playerIndex={playerIndex} logosOnly={usesLogo(slide)} />
        </div>
      </div>
    );
  }
  const lines = finalists.map((card) => lineFor(card, slide, ev));
  const best = bestByStat(lines);
  return (
    <div className="awn-finalists" style={{ "--awn-cols": finalists.length }}>
      {finalists.map((card, i) => (
        <PersonCard key={card.label} card={card} slide={slide} line={lines[i]} best={best} playerIndex={playerIndex} userTeam={userTeam} />
      ))}
    </div>
  );
}

/* ─────────────── screen 3: every result ─────────────── */

function ResultDetail({ slide, ev, rule, playerIndex }) {
  if (isRosterSlide(slide)) {
    return (
      <aside className="awn-detail" aria-live="polite">
        <header>
          <h2>{slide.awardLabel}</h2>
          <p>{meaningOf(slide)}</p>
        </header>
        <ol className="awn-ranking">
          {rosterSlotsFor(slide, ev).map((slot, i) => (
            <li key={`${slot.slot}-${i}`}>
              <span className="awn-rank">{slot.slot}</span>
              <Face player={resolvePlayer(slot.player || { name: slot.label }, playerIndex, slot.label)} />
              <span className="awn-who">
                <b>{slot.label}</b>
                {slot.teamName ? <small>{slot.teamName}</small> : null}
              </span>
            </li>
          ))}
        </ol>
      </aside>
    );
  }
  const team = isTeamSlide(slide);
  const winners = winnerCards(slide);
  const stats =
    winners.length === 1 && !team
      ? lineFor(winners[0], slide, ev)
      : winners.length > 1
        ? []
        : winnerStatRows(slide, ev).slice(0, 4);
  return (
    <aside className="awn-detail" aria-live="polite">
      <header>
        <h2>{plainName(slide)}</h2>
        <p>{meaningOf(slide)}</p>
      </header>
      <div className="awn-detail-winner">
        <WinnerFaces slide={slide} playerIndex={playerIndex} />
        <span className="awn-who">
          <b>{slide.winnerLabel}</b>
          {!team && slide.winnerTeamName ? <Club name={slide.winnerTeamName} logo={winnerLogo(slide)} /> : null}
        </span>
      </div>
      <Stats items={stats} />
      <Reasons lines={reasonsFor(slide, ev)} />
      <Ranking rows={rankingFor(slide, ev)} scoreLabel={scoreLabelFor(slide, ev)} playerIndex={playerIndex} logosOnly={usesLogo(slide)} />
      {rule ? (
        <section className="awn-block">
          <h3>How it's decided</h3>
          <p>{rule}</p>
        </section>
      ) : null}
    </aside>
  );
}

function WinnerFaces({ slide, playerIndex }) {
  if (usesLogo(slide)) return <Face logo={winnerLogo(slide)} />;
  const winners = winnerCards(slide);
  if (winners.length > 1) {
    return (
      <span className="awn-faces">
        {winners.slice(0, 2).map((card) => (
          <Face key={card.label} player={resolvePlayer(card.player, playerIndex, card.label)} />
        ))}
      </span>
    );
  }
  return <Face player={resolvePlayer(winners[0]?.player || slide.winnerPlayer, playerIndex, slide.winnerLabel)} logo={winnerLogo(slide)} />;
}

function Results({ slides, evFor, ruleByKey, playerIndex, userTeam, season, onPick }) {
  const cup = slides.find(isCupSlide) || null;
  const major = [...SHOW_ORDER].reverse().map((key) => slides.find((s) => s.awardKey === key)).filter(Boolean);
  const rest = slides.filter((s) => s !== cup && !major.includes(s));
  const clubWins = slides.filter((s) => !isCupSlide(s) && wonByClub(s, userTeam));
  const [pickId, setPickId] = useState(null);
  const pick = slides.find((s) => s.id === pickId) || clubWins[0] || major[0] || rest[0] || cup;
  const choose = (id) => {
    setPickId(id);
    onPick();
  };
  const row = (slide, big) => (
    <button
      key={slide.id}
      type="button"
      className={`awn-result${big ? " is-major" : ""}${wonByClub(slide, userTeam) ? " is-mine" : ""}`}
      aria-pressed={slide === pick}
      onClick={() => choose(slide.id)}
    >
      {isRosterSlide(slide) ? null : <WinnerFaces slide={slide} playerIndex={playerIndex} />}
      <span className="awn-who">
        <small>{plainName(slide)}</small>
        <b>{isRosterSlide(slide) ? "See the six players" : slide.winnerLabel}</b>
      </span>
    </button>
  );
  return (
    <div className="awn-results">
      <div className="awn-board">
        <section className="awn-headline">
          {cup ? (
            <button type="button" className="awn-cup" aria-pressed={cup === pick} onClick={() => choose(cup.id)}>
              <TeamLogo src={winnerLogo(cup)} className="is-face" />
              <span className="awn-who">
                <small>{`${season} Stanley Cup champions`.trim()}</small>
                <b>{cup.winnerLabel}</b>
              </span>
            </button>
          ) : null}
          <p className="awn-clubline">
            <b>
              {clubWins.length
                ? `Your club won ${clubWins.length} award${clubWins.length === 1 ? "" : "s"}`
                : "Your club won no awards this season"}
            </b>
            {clubWins.length ? <span>{clubWins.map((s) => `${plainName(s)}${isTeamSlide(s) ? "" : ` (${s.winnerLabel})`}`).join(", ")}</span> : null}
          </p>
        </section>
        {major.length ? (
          <section>
            <h2>Major trophies</h2>
            <div className="awn-grid is-major">{major.map((slide) => row(slide, true))}</div>
          </section>
        ) : null}
        {rest.length ? (
          <section>
            <h2>Other awards</h2>
            <div className="awn-grid">{rest.map((slide) => row(slide, false))}</div>
          </section>
        ) : null}
      </div>
      {pick ? <ResultDetail key={pick.id} slide={pick} ev={evFor(pick)} rule={ruleByKey[pick.awardKey] || ""} playerIndex={playerIndex} /> : null}
    </div>
  );
}

/* ─────────────── screen ─────────────── */

/** Permanent Awards Night franchise ceremony. */
export default function AwardsNight({ franchiseState = {}, eventData = {}, onContinue, onBack }) {
  const awards = useMemo(() => normalizeAwardsPayload(franchiseState, eventData), [franchiseState, eventData]);
  const slides = useMemo(() => safeArray(buildAwardsCeremonySlides(awards, franchiseState)), [awards, franchiseState]);
  // Plain-language rule for each trophy (backend AWARD_CRITERIA) and its evidence, keyed like the slides.
  const [ruleByKey, evidenceByKey] = useMemo(() => {
    const rules = {};
    const evidence = {};
    safeArray(awards).forEach((a) => {
      if (!a?.awardKey) return;
      if (typeof a.criteria === "string" && a.criteria) rules[a.awardKey] = a.criteria;
      const e = a.evidence || a.result?.evidence;
      if (e && typeof e === "object") evidence[a.awardKey] = e;
    });
    return [rules, evidence];
  }, [awards]);
  const evFor = useCallback((slide) => slideEvidence(slide) || evidenceByKey[slide?.awardKey] || null, [evidenceByKey]);
  const playerIndex = useMemo(() => buildPlayerIndex(franchiseState), [franchiseState]);
  const userTeamName = String(
    franchiseState?.user_team_name ||
      franchiseState?.user_team?.name ||
      franchiseState?.user_team?.team_name ||
      franchiseState?.team_name ||
      franchiseState?.team?.name ||
      ""
  );
  const userTeamId = franchiseState?.user_team_id ?? franchiseState?.userTeamId ?? franchiseState?.user_team?.team_id ?? null;
  const userTeam = useMemo(() => ({ name: userTeamName, id: userTeamId }), [userTeamName, userTeamId]);

  // The show: awards your club is up for that are not major, then the majors, Hart last.
  const show = useMemo(() => {
    const staged = slides.filter((s) => !isRosterSlide(s) && !isTeamSlide(s) && slideFinalists(s).length > 1);
    const majors = SHOW_ORDER.map((key) => staged.find((s) => s.awardKey === key)).filter(Boolean);
    const extra = staged.filter((s) => !majors.includes(s) && slideFinalists(s).some((c) => isUserCard(c, userTeam)));
    return [...extra, ...majors];
  }, [slides, userTeam]);

  const [view, setView] = useState(VIEW.OPEN);
  const [index, setIndex] = useState(0);
  const [revealedIds, setRevealedIds] = useState(() => new Set());
  const [continuing, setContinuing] = useState(false);
  const [continueError, setContinueError] = useState("");

  const slide = show[index] || null;
  const revealed = Boolean(slide && revealedIds.has(slide.id));
  const next = show[index + 1] || null;

  // Phones scroll the whole screen: start each new step (or picked result) at the top.
  const rootRef = useRef(null);
  const scrollToTop = useCallback(() => {
    if (rootRef.current) rootRef.current.scrollTop = 0;
  }, []);
  useEffect(scrollToTop, [scrollToTop, view, index, revealed]);

  /* dev diagnostics: fallback awards, missing finalists, missing logos, unresolved headshots */
  useEffect(() => {
    if (process.env.NODE_ENV === "production") return;
    let finalistsWithoutLogo = 0;
    let playersWithoutRosterMatch = 0;
    slides.forEach((s) => {
      slideFinalists(s).forEach((card) => {
        if (!cardLogo(card)) finalistsWithoutLogo += 1;
        if (!isTeamSlide(s) && !lookupPlayer(card?.player, playerIndex, card?.label)) playersWithoutRosterMatch += 1;
      });
    });
    console.debug("[AwardsNight]", {
      calculationFallbackAwards: countCalculationFallbackAwards(awards),
      awardsMissingFinalists: listAwardsMissingFinalists(slides),
      finalistsWithoutLogo,
      playersWithoutRosterMatch,
      playerIndexEntries: playerIndex.size,
    });
  }, [awards, playerIndex, slides]);

  useEffect(() => {
    setView(VIEW.OPEN);
    setIndex(0);
    setRevealedIds(new Set());
  }, [slides.length]);

  const goTo = useCallback((i) => {
    setIndex(i);
    setView(VIEW.STAGE);
  }, []);
  const goToResults = useCallback(() => setView(VIEW.RESULTS), []);

  const handleContinue = useCallback(async () => {
    if (continuing || typeof onContinue !== "function") return;
    setContinuing(true);
    setContinueError("");
    try {
      await onContinue();
    } catch (error) {
      const message =
        error?.response?.data?.detail ||
        error?.response?.data?.message ||
        (error?.message && /network/i.test(String(error.message))
          ? "Network error advancing the offseason. Return to Hub and use Resume Offseason Timeline."
          : null) ||
        error?.message ||
        "Could not continue the offseason.";
      setContinueError(String(message));
    } finally {
      setContinuing(false);
    }
  }, [continuing, onContinue]);

  // One primary button per screen, and it always says what happens next.
  let primary;
  if (!slides.length) primary = { label: "Continue to retirements", act: handleContinue };
  else if (view === VIEW.RESULTS) primary = { label: "Continue to retirements", act: handleContinue };
  else if (!show.length) primary = { label: "See the results", act: goToResults };
  else if (view === VIEW.OPEN) primary = { label: "Start the show", act: () => goTo(0) };
  else if (!revealed) primary = { label: "Reveal the winner", act: () => { setRevealedIds((prev) => new Set(prev).add(slide.id)); cheerWinner(slide, userTeam); } };
  else if (next) primary = { label: `Next: ${plainName(next)}`, act: () => goTo(index + 1) };
  else primary = { label: "See all results", act: goToResults };

  useEffect(() => {
    const onKey = (event) => {
      if (view === VIEW.RESULTS || !slides.length || event.repeat) return;
      if (event.target?.closest?.("input, select, textarea")) return;
      if (event.key === "Escape") goToResults();
      else if (event.key === " ") {
        if (event.target?.closest?.("button")) return;
        event.preventDefault();
        primary.act();
      } else if (view === VIEW.STAGE && event.key === "ArrowRight" && next) goTo(index + 1);
      else if (view === VIEW.STAGE && event.key === "ArrowLeft" && index > 0) goTo(index - 1);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  let body;
  if (!slides.length) {
    body = <p className="awn-empty">No award results yet. Finish the playoffs to see this season's winners.</p>;
  } else if (view === VIEW.RESULTS) {
    body = <Results slides={slides} evFor={evFor} ruleByKey={ruleByKey} playerIndex={playerIndex} userTeam={userTeam} season={seasonLabel(franchiseState)} onPick={scrollToTop} />;
  } else if (view === VIEW.STAGE && slide) {
    body = (
      <>
        <header className="awn-title">
          <h2>{plainName(slide)}</h2>
          <p>{meaningOf(slide)}</p>
        </header>
        <Stage key={`${slide.id}-${revealed}`} slide={slide} ev={evFor(slide)} revealed={revealed} playerIndex={playerIndex} userTeam={userTeam} />
      </>
    );
  } else {
    body = <Opening show={show} evFor={evFor} playerIndex={playerIndex} userTeam={userTeam} onPick={goTo} />;
  }

  let note = "";
  if (view === VIEW.OPEN && show.length) note = `${show.length} trophies on stage, then all ${slides.length} results.`;
  else if (view === VIEW.STAGE && !revealed) note = "Yellow marks the best of the finalists.";

  return (
    <section ref={rootRef} className="aw2-root awn-root" aria-label="Awards Night">
      <header className="aw2-top">
        <h1 className="aw2-top-name">Awards Night</h1>
        {view === VIEW.STAGE ? (
          <nav className="awn-run" aria-label="Tonight's trophies">
            {show.map((s, i) => (
              <button
                key={s.id}
                type="button"
                className={revealedIds.has(s.id) ? "is-done" : ""}
                aria-current={i === index ? "step" : undefined}
                onClick={() => goTo(i)}
              >
                {plainName(s).replace(/ (Trophy|Award)$/, "")}
              </button>
            ))}
          </nav>
        ) : null}
        {typeof onBack === "function" ? (
          <button type="button" className="aw2-quiet awn-leave" onClick={onBack}>
            Leave to hub
          </button>
        ) : null}
      </header>

      <main className="awn-main">{body}</main>

      <footer className="awn-foot">
        {continueError ? (
          <p className="is-error" role="alert">
            {continueError}
          </p>
        ) : note ? (
          <p>{note}</p>
        ) : null}
        <div>
          {slides.length && show.length && view !== VIEW.RESULTS ? (
            <button type="button" className="aw2-quiet" onClick={goToResults}>
              Skip to results
            </button>
          ) : null}
          <button type="button" className="aw2-go" onClick={primary.act} disabled={continuing}>
            {continuing ? "Continuing…" : primary.label}
          </button>
        </div>
      </footer>
    </section>
  );
}
