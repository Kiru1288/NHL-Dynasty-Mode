import DeskButton from "../components/desks/Desks";
import OfficeButton from "../components/desks/OfficeButton";
import { gameConfirm } from "../components/common/gameConfirm";
import { Honors } from "../components/legacy/LivingHall";
import React, { useCallback, useEffect, useMemo, useState } from "react";
import { useGameUI } from "../game/GameUIContext";
import { SCREENS } from "../game/constants";
import ArbitrationRoom from "../components/game/ArbitrationRoom";
import CapPlotRoom from "../components/contracts/CapPlotRoom";
import { getUpcomingFreeAgents, getContractOffice, qualifyRfa, releaseRfaRights, buyoutContract, waiveContract, buryContract, submitOfferSheet, matchOfferSheet, declineOfferSheet, fileArbitration, settleArbitration, getRosterMoves, moveRosterPlayer } from "../services/franchiseService";
import { resolveFranchiseTeamLogo } from "../utils/teamLogos";
import PlayerHeadshot from "../components/PlayerHeadshot";
import { ensurePlayerHeadshotFields } from "../utils/playerHeadshots";
import CapContractNegotiation from "../components/contracts/CapContractNegotiation";
import NegotiationRoom from "../components/contracts/NegotiationRoom";
import LeagueContracts from "./LeagueContracts";
import CapGrowthPanel from "../components/contracts/CapGrowthPanel";

const NHL_ROSTER_LIMIT = 23;
// The numbers the game itself fills the farm clubs to.
const AHL_ROSTER_LIMIT = 28;
const ECHL_ROSTER_LIMIT = 21;

function resolveUserOrganization(franchiseState, teamId) {
  const orgs = safeArray(franchiseState?.roster_browser?.organizations);
  const tid = String(teamId || franchiseState?.team?.id || franchiseState?.team_id || "");
  return orgs.find((org) => String(org.team_id) === tid) || orgs[0] || null;
}

export function activeRosterCount(rows, fallback) {
  if (!Array.isArray(rows)) return safeNum(fallback, 0);
  if (rows.length && rows.every(p => p.counts_active == null) && fallback != null) return safeNum(fallback, rows.length);
  return rows.filter(p => p.counts_active ?? !(p.retired || p.in_minors || p.is_buried || p.on_ir || p.on_ltir || /^(IR|LTIR)$/i.test(p.status))).length;
}

function buildRosterSlotSummary(franchiseState, snap, teamId) {
  const org = resolveUserOrganization(franchiseState, teamId);
  const nhlUsed = activeRosterCount(org?.nhl, snap?.active_roster_count);
  const ahlUsed = Array.isArray(org?.ahl) ? org.ahl.length : 0;
  const echlUsed = Array.isArray(org?.echl) ? org.echl.length : 0;
  // Backend org SPC total (assignment-agnostic). Prefer nhl_spcs_used alias, then contract_slots_used.
  const spcUsedRaw =
    snap?.nhl_spcs_used ??
    snap?.contract_slots_used ??
    franchiseState?.contract_slots?.used ??
    franchiseState?.team?.contract_slots_used;
  const spcUsed = Number.isFinite(Number(spcUsedRaw)) ? Number(spcUsedRaw) : null;
  const spcLimit = safeNum(
    snap?.nhl_spcs_limit ?? snap?.contract_slots_limit,
    50,
  );

  return {
    nhl: { used: nhlUsed, limit: NHL_ROSTER_LIMIT },
    ahl: { used: ahlUsed, limit: AHL_ROSTER_LIMIT },
    echl: { used: echlUsed, limit: ECHL_ROSTER_LIMIT },
    spc: spcUsed == null ? null : { used: spcUsed, limit: spcLimit },
    compact:
      spcUsed == null
        ? `NHL ${nhlUsed}/${NHL_ROSTER_LIMIT}`
        : `NHL SPCs ${spcUsed}/${spcLimit}`,
    subline:
      spcUsed == null
        ? `AHL ${ahlUsed}/${AHL_ROSTER_LIMIT} · ECHL ${echlUsed}/${ECHL_ROSTER_LIMIT}`
        : `NHL ${nhlUsed}/${NHL_ROSTER_LIMIT} · AHL ${ahlUsed}/${AHL_ROSTER_LIMIT} · ECHL ${echlUsed}/${ECHL_ROSTER_LIMIT}`,
    full:
      spcUsed == null
        ? `NHL ${nhlUsed}/${NHL_ROSTER_LIMIT} · AHL ${ahlUsed}/${AHL_ROSTER_LIMIT} · ECHL ${echlUsed}/${ECHL_ROSTER_LIMIT}`
        : `NHL SPCs ${spcUsed}/${spcLimit} · NHL ${nhlUsed}/${NHL_ROSTER_LIMIT} · AHL ${ahlUsed}/${AHL_ROSTER_LIMIT} · ECHL ${echlUsed}/${ECHL_ROSTER_LIMIT}`,
  };
}

const TABS = [
  { id: "ledger", label: "My contracts" },
  { id: "clubs", label: "Other clubs" },
  { id: "upcoming", label: "Free agents" },
  { id: "assignments", label: "Call-ups" },
  { id: "rfa", label: "RFA offers" },
  { id: "cap", label: "Cap" },
];

// Player file from the free-agent list (lazy: the roster dossier is a big module).
const AnyPlayerDossierLazy = React.lazy(() =>
  import("./RosterScreen").then((m) => ({ default: m.AnyPlayerDossier }))
);

const YEARS_SHOWN = 7;
const POSITION_GROUPS = [
  { id: "F", label: "Forwards" },
  { id: "D", label: "Defence" },
  { id: "G", label: "Goalies" },
];

function positionGroup(row) {
  const pos = String(row?.position || "").toUpperCase();
  return pos.startsWith("G") ? "G" : pos.startsWith("D") ? "D" : "F";
}

function playerKey(row) {
  return String(row?.player_id || row?.id || "");
}

function moneyShort(value) {
  const n = safeNum(value);
  return n <= 0 ? "$0" : `$${n >= 100 ? n.toFixed(0) : n.toFixed(1)}M`;
}

function seasonName(year) {
  return `${year}-${String((year + 1) % 100).padStart(2, "0")}`;
}

function yearsWord(n) {
  return `${n} year${n === 1 ? "" : "s"}`;
}

function Pix({ name }) {
  return <i className={`pxa is-${name}`} aria-hidden="true" />;
}

/** Everything the board needs about one deal, in one place. */
function dealOf(row, rosterById) {
  const live = rosterById?.get(playerKey(row)) || {};
  const left = Math.max(0, safeNum(row.years_left ?? row.years_remaining ?? row.yearsRemaining));
  const extYears = row.extension_signed ? safeNum(row.extension_years ?? row.extension_years_remaining) : 0;
  const clause = [live.contract?.clause_display, live.contract?.clause, clauseOf(row)]
    .map((c) => safeText(c, ""))
    .find((c) => c && c !== "None" && c !== "—") || "";
  const label = getValueLabel(row);
  return {
    left,
    extYears,
    extHit: safeNum(row.extension_aav_m),
    hit: safeNum(row.aav_m ?? row.aav),
    charge: safeNum(row.cap_charge_m ?? row.aav_m ?? row.aav),
    onIr: Boolean(row.on_ir),
    ovr: Math.round(safeNum(row.overall ?? row.ovr)),
    clause,
    // Unsigned RFA rights have no NHL deal, so they take no cap space and no NHL spot.
    level: String(row.roster_level || (left > 0 || extYears > 0 ? "NHL" : "RIGHTS")).toUpperCase(),
    rights: String(row.expiry_status || "").toUpperCase().includes("RFA") ? "RFA" : "UFA",
    ending: isExpiringRow(row),
    value: valueKey(label) === "bargain" ? "good" : valueKey(label) === "bad" ? "bad" : "",
    season: assignStatLine(live),
    live,
  };
}

function clauseWords(clause) {
  const c = String(clause || "").toUpperCase();
  if (!c) return "";
  if (c.includes("NMC")) return "No-move clause. He can't be traded, waived or sent down unless he agrees.";
  if (c.startsWith("M") || c.includes("MOD")) return "Limited no-trade clause. He can block a trade to some clubs.";
  return "No-trade clause. He has to agree to any trade.";
}

const LEDGER_FILTERS = [
  { id: "all", label: "Everyone", test: () => true },
  { id: "nhl", label: "NHL", test: (d) => d.level === "NHL" },
  { id: "minors", label: "Minors", test: (d) => d.level !== "NHL" && d.level !== "RIGHTS" },
  { id: "ending", label: "Ends this year", test: (d) => d.ending },
  { id: "good", label: "Good value", test: (d) => d.value === "good" },
  { id: "bad", label: "Overpaid", test: (d) => d.value === "bad" },
  { id: "clause", label: "Has a clause", test: (d) => Boolean(d.clause) },
];

const LEDGER_SORTS = {
  hit: { label: "Cap hit", fn: (a, b) => b.deal.hit - a.deal.hit },
  ovr: { label: "Overall", fn: (a, b) => b.deal.ovr - a.deal.ovr },
  term: { label: "Ends soonest", fn: (a, b) => a.deal.left - b.deal.left },
  age: { label: "Youngest", fn: (a, b) => safeNum(a.row.age, 99) - safeNum(b.row.age, 99) },
  name: { label: "Name", fn: (a, b) => safeText(a.row.name, "").localeCompare(safeText(b.row.name, "")) },
};

function Choices({ label, items, value, onPick }) {
  return (
    <div className="ctr-seg" role="group" aria-label={label}>
      {items.map((item) => (
        <button
          key={item.id}
          type="button"
          className={value === item.id ? "is-on" : ""}
          aria-pressed={value === item.id}
          disabled={item.count === 0 && value !== item.id}
          onClick={() => onPick(item.id)}
        >
          {item.label}{item.count == null ? null : <small>{item.count}</small>}
        </button>
      ))}
    </div>
  );
}

/** One square per season: what he is signed for now, the extension after it, and what he becomes. */
function YearTrack({ deal, startYear }) {
  const end = deal.left + deal.extYears;
  return (
    <span className="ctr-track" title={`Signed through ${startYear + end}`}>
      {Array.from({ length: YEARS_SHOWN }, (_, i) => (
        <i key={i} className={i < deal.left ? "is-now" : i < end ? "is-next" : i === end ? `is-${deal.rights.toLowerCase()}` : ""}>
          {i === end ? deal.rights : null}
        </i>
      ))}
    </span>
  );
}

function ContractRow({ row, deal, startYear, ceiling, isPicked, onPick }) {
  const player = buildHeadshotPlayer(row);
  return (
    <button type="button" className={`ctr-row${isPicked ? " is-picked" : ""}`} aria-pressed={isPicked} onClick={() => onPick(row)}>
      <span className="ctr-who">
        <PlayerHeadshot player={player} size="sm" className="ctr-face" />
        <span>
          <b>{safeText(row.name, "Player")}</b>
          <small>{[safeText(row.position, ""), row.age ? `age ${row.age}` : "", deal.level === "RIGHTS" ? "not signed" : deal.level !== "NHL" ? deal.level : ""].filter(Boolean).join(", ")}</small>
        </span>
      </span>
      <b className={`ctr-ovr tone-${ovrPopTone(deal.ovr)}`}>{deal.ovr || ""}</b>
      <span className="ctr-hit">
        <b>{formatMoneyM(deal.hit)}</b>
        {ceiling > 0 && deal.hit > 0 ? <small>{((deal.hit / ceiling) * 100).toFixed(1)}% of cap</small> : null}
      </span>
      <span className="ctr-form">
        <b>{deal.season.line}</b>
        {deal.season.war != null ? <small>{deal.season.war > 0 ? "+" : ""}{deal.season.war.toFixed(1)} wins added</small> : null}
      </span>
      <YearTrack deal={deal} startYear={startYear} />
      <span className="ctr-end">{deal.left > 0 ? `to ${startYear + deal.left + deal.extYears}` : "Ending"}</span>
      <span className="ctr-notes">
        {deal.value ? <b className={`is-${deal.value}`}>{deal.value === "good" ? "Good value" : "Overpaid"}</b> : null}
        {deal.extYears ? <small>Then {formatMoneyM(deal.extHit)} for {yearsWord(deal.extYears)}</small> : null}
        {deal.clause ? <small>{deal.clause}</small> : null}
      </span>
    </button>
  );
}

function LedgerTab({ entries, committed, startYear, ceiling, onPick, pickedId }) {
  const [filter, setFilter] = useState("all");
  const [search, setSearch] = useState("");
  const [sort, setSort] = useState("hit");

  const filters = useMemo(
    () => LEDGER_FILTERS.map((f) => ({ id: f.id, label: f.label, count: entries.filter((e) => f.test(e.deal)).length })),
    [entries],
  );
  const groups = useMemo(() => {
    const q = search.trim().toLowerCase();
    const test = LEDGER_FILTERS.find((f) => f.id === filter)?.test || (() => true);
    const rows = entries
      .filter((e) => test(e.deal))
      .filter((e) => !q || `${e.row.name} ${e.row.position}`.toLowerCase().includes(q))
      .sort((a, b) => LEDGER_SORTS[sort].fn(a, b) || b.deal.ovr - a.deal.ovr);
    return [
      ...POSITION_GROUPS.map((g) => ({ ...g, rows: rows.filter((e) => e.deal.level === "NHL" && positionGroup(e.row) === g.id) })),
      { id: "rights", label: "Not signed, you hold his rights", rows: rows.filter((e) => e.deal.level === "RIGHTS") },
      { id: "minors", label: "In the minors", rows: rows.filter((e) => e.deal.level !== "NHL" && e.deal.level !== "RIGHTS") },
    ].filter((g) => g.rows.length);
  }, [entries, filter, search, sort]);

  return (
    <section className="ctr-sheet" aria-label="My contracts">
      <div className="ctr-tools">
        <Choices label="Show" items={filters} value={filter} onPick={setFilter} />
        <label className="ctr-pick"><span>Sort by</span>
          <select value={sort} onChange={(e) => setSort(e.target.value)}>
            {Object.entries(LEDGER_SORTS).map(([id, s]) => <option key={id} value={id}>{s.label}</option>)}
          </select>
        </label>
        <input type="search" value={search} onChange={(e) => setSearch(e.target.value)} placeholder="Find a player" aria-label="Find a player" />
      </div>
      <div className="ctr-board">
        <div className="ctr-row ctr-cols" aria-hidden="true">
          <span>Player</span><span>OVR</span><span>Cap hit</span><span>This season</span>
          <span className="ctr-track">
            {committed.map((total, i) => <i key={i}>{seasonName(startYear + i).slice(2)}<small>{moneyShort(total)}</small></i>)}
          </span>
          <span>Notes</span>
        </div>
        {groups.map((g) => (
          <React.Fragment key={g.id}>
            <h3 className={`ctr-band is-${g.id}`}>
              <span>{g.label}</span>
              <small>{g.rows.length} player{g.rows.length === 1 ? "" : "s"}, {formatMoneyM(g.rows.reduce((sum, e) => sum + e.deal.hit, 0))}</small>
            </h3>
            {g.rows.map(({ row, deal }) => (
              <ContractRow key={playerKey(row)} row={row} deal={deal} startYear={startYear} ceiling={ceiling} isPicked={pickedId === playerKey(row)} onPick={onPick} />
            ))}
          </React.Fragment>
        ))}
        {!groups.length ? <p className="ctr-none">Nobody matches that.</p> : null}
      </div>
    </section>
  );
}

const FA_SORTS = {
  ovr: { label: "Best first", fn: (a, b) => safeNum(b.overall) - safeNum(a.overall) },
  young: { label: "Youngest", fn: (a, b) => safeNum(a.age, 99) - safeNum(b.age, 99) },
  cheap: { label: "Cheapest ask", fn: (a, b) => safeNum(a.projected_ask_m, 99) - safeNum(b.projected_ask_m, 99) },
  dear: { label: "Biggest ask", fn: (a, b) => safeNum(b.projected_ask_m) - safeNum(a.projected_ask_m) },
};
const FA_PAGE = 60;

/** Everyone still unsigned for next July. A player who signs drops off the list. */
function UpcomingFreeAgentsTab({ franchiseState, statsRevision, startRights = "all" }) {
  const [data, setData] = useState(null);
  const [err, setErr] = useState("");
  const [scope, setScope] = useState("league");
  const [rights, setRights] = useState(startRights);
  const [pos, setPos] = useState("all");
  const [sort, setSort] = useState("ovr");
  const [search, setSearch] = useState("");
  const [shown, setShown] = useState(FA_PAGE);
  const [dossierId, setDossierId] = useState("");

  useEffect(() => {
    let alive = true;
    setErr("");
    getUpcomingFreeAgents()
      .then((d) => alive && setData(d || { rows: [] }))
      .catch((e) => alive && setErr(String(e?.message || "Could not load the free agents")));
    return () => {
      alive = false;
    };
  }, [statsRevision]);

  useEffect(() => { setShown(FA_PAGE); }, [scope, rights, pos, sort, search]);

  const scoped = useMemo(
    () => safeArray(data?.rows).filter((r) => r.status === "expiring" && (scope === "team" ? r.is_user_team : true)),
    [data, scope],
  );
  const isRfa = (r) => String(r.rights || "").toUpperCase() === "RFA";
  const rows = useMemo(() => {
    const q = search.trim().toLowerCase();
    return scoped
      .filter((r) => rights === "all" || (rights === "rfa") === isRfa(r))
      .filter((r) => pos === "all" || positionGroup(r) === pos)
      .filter((r) => !q || [r.name, r.team_abbrev, r.position].join(" ").toLowerCase().includes(q))
      .sort((a, b) => FA_SORTS[sort].fn(a, b) || FA_SORTS.ovr.fn(a, b));
  }, [scoped, rights, pos, sort, search]);
  const rfaCount = scoped.filter(isRfa).length;
  const july = data?.fa_year ? `July ${data.fa_year}` : "next July";

  return (
    <section className="ctr-sheet" aria-label="Free agents next July">
      <div className="ctr-tools">
        <Choices label="Whose players" items={[{ id: "league", label: "Whole league" }, { id: "team", label: "My club" }]} value={scope} onPick={setScope} />
        <Choices
          label="Kind"
          items={[{ id: "all", label: "All", count: scoped.length }, { id: "ufa", label: "UFA", count: scoped.length - rfaCount }, { id: "rfa", label: "RFA", count: rfaCount }]}
          value={rights}
          onPick={setRights}
        />
        <Choices label="Position" items={[{ id: "all", label: "Any" }, ...POSITION_GROUPS]} value={pos} onPick={setPos} />
        <label className="ctr-pick"><span>Sort by</span>
          <select value={sort} onChange={(e) => setSort(e.target.value)}>
            {Object.entries(FA_SORTS).map(([id, s]) => <option key={id} value={id}>{s.label}</option>)}
          </select>
        </label>
        <input type="search" value={search} onChange={(e) => setSearch(e.target.value)} placeholder="Find a player or club" aria-label="Find a player or club" />
      </div>
      <p className="ctr-lede">
        <b>Their deals end in {july} and nobody has re-signed them.</b> UFA: any club can sign him. RFA: his club can keep him by matching your offer.
      </p>
      {err ? <p className="ctr-none">{err}</p> : null}
      {!data && !err ? <p className="ctr-none">Loading...</p> : null}
      {data && !rows.length ? <p className="ctr-none">Nobody matches that.</p> : null}
      <div className="ctr-cards">
        {rows.slice(0, shown).map((r) => {
          const now = safeNum(r.cap_hit_m);
          const ask = safeNum(r.projected_ask_m);
          const logo = resolveFranchiseTeamLogo({ abbreviation: r.team_abbrev, team_id: r.team_id });
          return (
            <button key={r.player_id} type="button" className={`ctr-fa is-${isRfa(r) ? "rfa" : "ufa"}${r.is_user_team ? " is-mine" : ""}`} onClick={() => setDossierId(r.player_id)}>
              <PlayerHeadshot player={ensurePlayerHeadshotFields({ ...r, id: r.player_id, ovr: safeNum(r.overall) / 99 })} size="md" className="ctr-face" />
              <span className="ctr-fa__who">
                <b>{safeText(r.name, "Player")}</b>
                <small>{logo ? <img src={logo} alt="" /> : null}{[r.team_abbrev, r.position, r.age ? `age ${r.age}` : ""].filter(Boolean).join(", ")}</small>
              </span>
              <b className={`ctr-ovr tone-${ovrPopTone(r.overall)}`}>{r.overall ?? ""}</b>
              <span className="ctr-fa__deal">
                <span><small>Now</small><b>{now > 0 ? formatMoneyM(now) : "None"}</b></span>
                <span className={ask > now ? "is-up" : "is-down"}><small>{r.unsigned_rights ? "Qualifying offer" : "Will want"}</small><b>{ask > 0 ? formatMoneyM(ask) : "Minimum"}</b></span>
                <em>{isRfa(r) ? "RFA" : "UFA"}</em>
              </span>
            </button>
          );
        })}
      </div>
      {rows.length > shown ? <button type="button" className="ctr-more" onClick={() => setShown((n) => n + FA_PAGE)}>Show {Math.min(FA_PAGE, rows.length - shown)} more of {rows.length - shown}</button> : null}
      {dossierId ? (
        <React.Suspense fallback={null}>
          <AnyPlayerDossierLazy playerId={dossierId} seed={null} franchiseState={franchiseState} onClose={() => setDossierId("")} />
        </React.Suspense>
      ) : null}
    </section>
  );
}

function safeArray(v) {
  return Array.isArray(v) ? v : [];
}

function safeNum(v, fb = 0) {
  const n = Number(v);
  return Number.isFinite(n) ? n : fb;
}

function safeText(v, fb = "—") {
  if (v === null || v === undefined || v === "") return fb;
  return String(v);
}

function formatMoneyM(v) {
  const n = safeNum(v, NaN);
  if (!Number.isFinite(n)) return "—";
  if (n === 0) return "$0";
  return `$${n.toFixed(2)}M`;
}

function getCapSnap(data) {
  const snap = { ...(data?.cap_snapshot || data?.team_cap || {}) };
  const used = safeNum(snap.total_cap_hit_m);
  const limit = safeNum(snap.upper_limit_m);
  const team = data?.team || {};
  snap.usable_cap_space_m = safeNum(
    snap.usable_cap_space_m,
    safeNum(team.cap_space, safeNum(team.cap_space_m, limit - used)),
  );
  return snap;
}

function valueKey(value, tags = []) {
  const text = `${value || ""} ${safeArray(tags).join(" ")}`.toLowerCase();

  if (text.includes("casualty") || text.includes("bad") || text.includes("overpaid") || text.includes("heavy")) {
    return "bad";
  }

  if (text.includes("bargain") || text.includes("deal") || text.includes("elc")) {
    return "bargain";
  }

  if (text.includes("core")) {
    return "core";
  }

  return "neutral";
}


function getValueLabel(row) {
  const tags = safeArray(row?.tags);
  const value = safeText(row?.contract_value_score, "");

  if (tags.some((t) => /casualty|bad|overpaid|heavy/i.test(t))) return "Risk";
  if (tags.some((t) => /bargain|deal|elc/i.test(t))) return "Deal";
  if (value && value !== "—") return value;

  return "Fair";
}

function buildHeadshotPlayer(row) {
  const ovr = safeNum(row?.overall ?? row?.ovr, 0);

  return ensurePlayerHeadshotFields({
    ...row,
    ovr: ovr / 99,
    position: row?.position,
    age: row?.age,
  });
}

function ovrPopTone(ovr) {
  const n = safeNum(ovr, 0);
  if (n >= 92) return "gold";
  if (n >= 86) return "cyan";
  if (n >= 80) return "blue";
  return "muted";
}

function isExpiringRow(row) {
  const yrs = safeNum(row?.years_remaining ?? row?.yearsRemaining, 99);
  return !row?.extension_signed && (yrs <= 1 || row?.contract_status === "expiring" || row?.pending_july1_expiry);
}

function clauseOf(row) {
  const c = safeText(row?.clause_label, "");
  return c && c !== "None" && c !== "—" ? c : "";
}

function ContractRosterMoves({ row, onMoved }) {
  const playerId = String(row?.player_id || row?.id || "");
  const [moves, setMoves] = useState([]);
  const [meta, setMeta] = useState({});
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [note, setNote] = useState("");

  useEffect(() => {
    let cancelled = false;
    setError("");
    setNote("");
    setMoves([]);
    if (!playerId || row?.own_ufa || row?.contract_status === "own_ufa") {
      return undefined;
    }
    getRosterMoves(playerId)
      .then((data) => {
        if (cancelled) return;
        setMeta(data || {});
        setMoves(Array.isArray(data?.actions) ? data.actions : []);
        if (data && data.ok === false && data.reason) setError(String(data.reason));
      })
      .catch((err) => {
        if (!cancelled) setError(err?.message || "Could not load roster moves");
      });
    return () => {
      cancelled = true;
    };
  }, [playerId, row?.own_ufa, row?.contract_status]);

  if (!playerId || row?.own_ufa || row?.contract_status === "own_ufa") {
    return null;
  }

  const runMove = async (action) => {
    setBusy(action);
    setError("");
    setNote("");
    try {
      let result = await moveRosterPlayer({ player_id: playerId, action });
      if (!result?.ok && result?.requires_waivers) {
        const ok = await gameConfirm(
          `${row.name || "Player"} is waiver eligible. Sending him down puts him on waivers for 24 hours, and another club can claim him.`,
          { title: "Waiver eligible", confirmLabel: "Place on waivers" }
        );
        if (!ok) {
          setError("Waivers required — move cancelled");
          return;
        }
        result = await moveRosterPlayer({
          player_id: playerId,
          action,
          confirm_waivers: true,
        });
      }
      if (!result?.ok) {
        setError(result?.reason || "Move failed");
        return;
      }
      setNote(result.moved || "Move completed");
      setMoves(Array.isArray(result.available_moves) ? result.available_moves : []);
      if (typeof onMoved === "function") onMoved(result);
    } catch (err) {
      setError(err?.message || "Move failed");
    } finally {
      setBusy("");
    }
  };

  return (
    <div className="ctr-acts">
      <h3>{meta.location ? `He's in the ${String(meta.location).toUpperCase()}` : "Where he plays"}</h3>
      {meta.offseason_locked ? (
        <p>{meta.locked_reason || "It's the offseason. Moves open at training camp."}</p>
      ) : moves.length ? (
        moves.map((m) => (
          <div key={m.id}>
            <button type="button" className="ctr-alt" disabled={Boolean(busy) || m.enabled === false} onClick={() => runMove(m.id)}>{busy === m.id ? "Moving..." : m.label}</button>
            {m.requires_waivers || m.reason || m.note ? <small>{m.requires_waivers ? "Another club can claim him on waivers." : m.reason || m.note}</small> : null}
          </div>
        ))
      ) : (
        <p>{error || "He can't be moved right now."}</p>
      )}
      {note ? <p className="ctr-note">{note}</p> : null}
      {error && moves.length ? <p className="ctr-note is-bad">{error}</p> : null}
    </div>
  );
}

const CONTRACT_ACTION_ID_MAP = {
  negotiate_extension: "re-sign",
  negotiate: "re-sign",
  qualify_rfa: "qualify-rfa",
  walk_away: "release-rights",
  buyout: "buyout",
  waive: "waive",
  bury: "bury",
  arbitration_file: "arbitration-file",
  arbitration_settle: "arbitration-settle",
  match_offer_sheet: "match-offer-sheet",
  decline_offer_sheet: "decline-offer-sheet",
};

function mapContractActionId(id) {
  const key = String(id || "");
  return CONTRACT_ACTION_ID_MAP[key] || key;
}

const NEGOTIATE_ACTION_IDS = new Set(["re-sign", "negotiate", "negotiate-extension"]);

function isNegotiateAction(actionId) {
  const id = String(actionId || "").toLowerCase();
  return NEGOTIATE_ACTION_IDS.has(id) || id === "negotiate_extension";
}

function buildContractPanelActions(row) {
  const apiActions = safeArray(row.available_actions).filter(
    (a) => a && a.enabled !== false && a.id !== "view_dossier",
  );
  const plotEligible =
    Boolean(row.can_buyout || row.can_waive || row.is_signed !== false) &&
    Number(row.aav_m || row.cap_hit_m || row.current_cap_hit || 0) >= 0.9;
  if (apiActions.length) {
    const mapped = apiActions.map((a) => ({
      id: mapContractActionId(a.id),
      label: safeText(a.label, "Action"),
    }));
    // The server's action list never includes the plot; it was only ever added in the
    // fallback branch, so it vanished whenever the API sent actions (always).
    if (plotEligible && !mapped.some((a) => a.id === "cap-plot")) {
      mapped.push({ id: "cap-plot", label: "Make the cap hit disappear…" });
    }
    if (plotEligible && !mapped.some((a) => a.id === "cap-frame")) {
      mapped.push({ id: "cap-frame", label: "Frame him for a crime…" });
    }
    return mapped;
  }

  const actions = [];
  if (row.can_negotiate) actions.push({ id: "re-sign", label: "Re-sign" });
  if (row.can_qualify) actions.push({ id: "qualify-rfa", label: "Qualify RFA" });
  if (row.can_release_rights) actions.push({ id: "release-rights", label: "Release Rights" });
  if (row.can_file_arbitration || (row.arbitration_eligible && !row.arbitration_filed)) {
    actions.push({ id: "arbitration-file", label: "File Arbitration" });
  }
  if (row.arbitration_filed) {
    actions.push({ id: "arbitration-settle", label: row.award_aav_m ? "See the Ruling" : "Go to the Hearing" });
  }
  if (row.offer_sheet_pending || row.pending_offer_sheet) {
    actions.push({ id: "match-offer-sheet", label: "Match Offer Sheet" });
    actions.push({ id: "decline-offer-sheet", label: "Decline Offer Sheet" });
  }
  if (row.can_buyout) actions.push({ id: "buyout", label: "Buyout" });
  if (row.can_waive) actions.push({ id: "waive", label: "Waive" });
  if (row.can_bury || row.can_waive) actions.push({ id: "bury", label: "Bury" });
  // The dark option: only real contracts with term left.
  if ((row.can_buyout || row.can_waive) && Number(row.aav_m || row.cap_hit_m || row.current_cap_hit || 0) >= 0.9) {
    actions.push({ id: "cap-plot", label: "Make the cap hit disappear…" });
    actions.push({ id: "cap-frame", label: "Frame him for a crime…" });
  }
  return actions;
}

function RfaSheetsTab({ data, onSelect, selectedId, sheetDraft, setSheetDraft, onFileSheet, onResolveSheet, busy }) {
  const ownRfa = safeArray(data?.rfa_rights);
  const targets = safeArray(data?.offer_sheet_targets);
  const pending = safeArray(data?.pending_offer_sheets);
  const selected =
    targets.find((r) => String(r.player_id) === String(selectedId)) ||
    ownRfa.find((r) => String(r.player_id) === String(selectedId)) ||
    null;
  const face = (row) => <PlayerHeadshot player={buildHeadshotPlayer(row)} size="md" className="ctr-face" />;

  return (
    <section className="ctr-sheet" aria-label="RFA offers">
      {pending.length ? (
        <div className="ctr-block is-urgent">
          <h2>Another club made your player an offer</h2>
          {pending.map((sheet) => (
            <div key={`${sheet.player_id}-${sheet.offering_team_id}`} className="ctr-sheetoffer">
              <span>
                <b>{safeText(sheet.name || sheet.player_id)}</b>
                <small>{formatMoneyM(sheet.aav_m)} for {yearsWord(safeNum(sheet.years, 1))}. If you let him go you get: {safeText(sheet.compensation_label || sheet.compensation_tier, "nothing")}.</small>
                {sheet.days_remaining != null || sheet.expires_day != null ? <small>{Math.max(0, Number(sheet.days_remaining ?? 0))} days left to decide</small> : null}
              </span>
              <button type="button" className="ctr-go" disabled={busy} onClick={() => onResolveSheet("match", sheet)}>Match and keep him</button>
              <button type="button" className="ctr-alt" disabled={busy} onClick={() => onResolveSheet("decline", sheet)}>Let him go</button>
            </div>
          ))}
        </div>
      ) : null}

      {ownRfa.length ? (
        <div className="ctr-block">
          <h2>Your RFAs</h2>
          <p>You hold their rights. Pick one to make a qualifying offer or let him go.</p>
          <div className="ctr-cards">
            {ownRfa.map((row) => (
              <button key={row.player_id} type="button" className={`ctr-fa is-rfa${selectedId === row.player_id ? " is-picked" : ""}`} aria-pressed={selectedId === row.player_id} onClick={() => onSelect(row)}>
                {face(row)}
                <span className="ctr-fa__who"><b>{safeText(row.name)}</b><small>{[row.position, row.age ? `age ${row.age}` : ""].filter(Boolean).join(", ")}</small></span>
                <b className={`ctr-ovr tone-${ovrPopTone(row.overall)}`}>{safeNum(row.overall) || ""}</b>
                <span className="ctr-fa__deal">
                  <span><small>Qualifying offer</small><b>{formatMoneyM(row.qualifying_offer_aav_m)}</b></span>
                  <span><small>Where it stands</small><b>{row.arbitration_filed ? "In arbitration" : row.offer_sheet_pending ? "Has an offer" : "Yours to sign"}</b></span>
                </span>
              </button>
            ))}
          </div>
        </div>
      ) : null}

      {targets.length ? (
        <div className="ctr-block">
          <h2>RFAs you can go after</h2>
          <p>Make an offer. If his club won't match it, he's yours and you send them draft picks.</p>
          <div className="ctr-cards">
            {targets.map((row) => {
              const on = selectedId === row.player_id;
              return (
                <button
                  key={`${row.rights_team_id}-${row.player_id}`}
                  type="button"
                  className={`ctr-fa is-rfa${on ? " is-picked" : ""}`}
                  aria-pressed={on}
                  onClick={() => {
                    onSelect(row);
                    setSheetDraft({ aav_m: String(row.suggested_aav_m || row.qualifying_offer_aav_m || 1), years: "4" });
                  }}
                >
                  {face(row)}
                  <span className="ctr-fa__who"><b>{safeText(row.name)}</b><small>{[row.rights_team_abbrev, row.position].filter(Boolean).join(", ")}</small></span>
                  <b className={`ctr-ovr tone-${ovrPopTone(row.overall)}`}>{safeNum(row.overall) || ""}</b>
                  <span className="ctr-fa__deal">
                    <span><small>Offer it takes</small><b>{formatMoneyM(row.suggested_aav_m)}</b></span>
                    <span><small>Picks you send</small><b>{safeText(row.compensation_preview?.label, "No picks")}</b></span>
                  </span>
                </button>
              );
            })}
          </div>
        </div>
      ) : null}

      {selected?.offer_sheet_eligible && selected?.rights_team_id ? (
        <form className="ctr-offer" onSubmit={(e) => { e.preventDefault(); onFileSheet(selected, sheetDraft); }}>
          <h2>Offer for {safeText(selected.name)}</h2>
          <label><span>Cap hit, in millions</span>
            <input type="number" step="0.025" min="0" value={sheetDraft.aav_m} onChange={(e) => setSheetDraft((d) => ({ ...d, aav_m: e.target.value }))} />
          </label>
          <label><span>Years</span>
            <input type="number" min="1" max={Math.max(1, Number(data?.signing_bonus?.max_term_ufa || 6))} value={sheetDraft.years} onChange={(e) => setSheetDraft((d) => ({ ...d, years: e.target.value }))} />
          </label>
          <button type="submit" className="ctr-go" disabled={busy}>Send the offer</button>
        </form>
      ) : null}
      {!pending.length && !ownRfa.length && !targets.length ? <p className="ctr-none">No RFA offers to make or answer right now.</p> : null}
    </section>
  );
}

function actionHint(id, row) {
  const buy = row.buyout_estimate || {};
  if (id === "buyout" && buy.years) {
    return `He leaves. You pay ${formatMoneyM(buy.annualPenalty)} of cap for ${yearsWord(safeNum(buy.years))}${safeNum(buy.capSavings) > 0 ? ` and save ${formatMoneyM(buy.capSavings)} this season` : ""}.`;
  }
  if (id === "waive") return "Any club can claim him for free. If nobody does, he goes to the minors.";
  if (id === "bury") return safeNum(row.bury_savings_m) > 0 ? `Sends him to the minors and saves ${formatMoneyM(row.bury_savings_m)} of cap.` : "Sends him to the minors.";
  if (id === "qualify-rfa") return `Keeps his rights for ${formatMoneyM(row.qualifying_offer_aav_m)}.`;
  if (id === "release-rights") return "He becomes a free agent and you get nothing back.";
  if (id === "arbitration-file") return "A judge sets his salary.";
  return "";
}

function ContractActionPanel({ row, deal, startYear, ceiling, onClose, onAction, busy, onRosterMoved, onOpenNegotiate }) {
  const buy = row.buyout_estimate || {};
  const pot = safeNum(row.potential ?? row.pot);
  const ovr = Math.round(safeNum(row.overall ?? row.ovr));
  const fair = safeNum(row.extension_estimate?.likelyAav) / 1.02;
  const gap = deal.hit - fair;
  const actions = buildContractPanelActions(row);
  const primary = actions.find((a) => isNegotiateAction(a.id)) || null;
  const dirty = actions.filter((a) => a.id === "cap-plot" || a.id === "cap-frame");
  const others = actions.filter((a) => a !== primary && !dirty.includes(a));
  const run = (a) => (isNegotiateAction(a.id) ? onOpenNegotiate?.(row) : onAction(a.id, row));
  const facts = [
    ["Share of the cap", ceiling > 0 && deal.hit > 0 ? `${((deal.hit / ceiling) * 100).toFixed(1)}%` : ""],
    ["Signed through", deal.left > 0 ? String(startYear + deal.left) : "This summer"],
    ["Then he is", deal.extYears ? `Yours for ${yearsWord(deal.extYears)} at ${formatMoneyM(deal.extHit)}` : deal.rights === "RFA" ? "An RFA. You keep his rights" : "A UFA. Free to leave"],
    ["Deal type", row.entry_level ? "Entry-level" : row.two_way ? "Two-way" : "One-way"],
    ["Fair price", fair > 0 ? formatMoneyM(fair) : ""],
    ["He wants", safeNum(row.player_ask_aav_m) > 0 && !deal.extYears ? `${formatMoneyM(row.player_ask_aav_m)} for ${yearsWord(safeNum(row.requested_term, 1))}` : ""],
    ["This season", deal.season.line],
    ["Agent", [row.agent?.name, row.agent?.deal_difficulty_label].filter(Boolean).join(", ")],
  ].filter(([, v]) => v);

  return (
    <aside className="ctr-side" aria-label={`${safeText(row.name, "Player")} contract`}>
      <section className="ctr-file">
        <header>
          <PlayerHeadshot player={buildHeadshotPlayer(row)} size="lg" className="ctr-face" />
          <div>
            <h2>{safeText(row.name, "Player")}</h2>
            <p>{[row.position, row.age ? `age ${row.age}` : "", deal.level === "RIGHTS" ? "not signed" : deal.level].filter(Boolean).join(", ")}</p>
            <p><b className={`ctr-ovr tone-${ovrPopTone(ovr)}`}>{ovr || ""}</b>{pot > ovr ? <span>could reach {pot}</span> : <span>overall</span>}</p>
            <Honors pid={playerKey(row)} compact />
          </div>
          <button type="button" onClick={onClose} aria-label="Close">✕</button>
        </header>
        <div className="ctr-file__price">
          <strong>{formatMoneyM(deal.hit)}</strong>
          <p>
            {deal.left > 0 ? `a year, ${yearsWord(deal.left)} left` : "deal is ending"}
            {fair > 0 && Math.abs(gap) >= 0.4 ? <b className={gap > 0 ? "is-bad" : "is-good"}>{formatMoneyM(Math.abs(gap))} {gap > 0 ? "more" : "less"} than he's worth</b> : null}
          </p>
        </div>
        <YearTrack deal={deal} startYear={startYear} />
        <dl>{facts.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>
        {deal.clause ? <p className="ctr-file__clause">{clauseWords(deal.clause)}</p> : null}

        <div className="ctr-acts">
          {primary ? <button type="button" className="ctr-go" disabled={busy} onClick={() => run(primary)}>{primary.label}</button> : null}
          {others.map((a) => (
            <div key={a.id}>
              <button type="button" className="ctr-alt" disabled={busy} onClick={() => run(a)}>{a.label}</button>
              {actionHint(a.id, row) ? <small>{actionHint(a.id, row)}</small> : null}
            </div>
          ))}
          {!primary && !others.length ? <p>{safeText(row.ineligible_reason, "") || "Nothing to do with this deal right now."}</p> : null}
        </div>
        <ContractRosterMoves row={row} onMoved={onRosterMoved} />
        {safeArray(buy.schedule).length > 1 ? (
          <details>
            <summary>Buyout, year by year</summary>
            <dl>{buy.schedule.map((s, i) => <div key={s.season || i}><dt>{s.season || seasonName(startYear + i)}</dt><dd>{formatMoneyM(s.buyout_cap_hit_m ?? s.cap_hit_m ?? s.charge_m)}</dd></div>)}</dl>
          </details>
        ) : null}
        {dirty.length ? (
          <details>
            <summary>Dirty tricks</summary>
            <div className="ctr-acts">{dirty.map((a) => <button key={a.id} type="button" className="ctr-alt" disabled={busy} onClick={() => run(a)}>{a.label}</button>)}</div>
          </details>
        ) : null}
      </section>
    </aside>
  );
}

/** Nobody picked yet: show the deals that need a decision instead of an empty box. */
function ContractToDo({ entries, onPick }) {
  const ending = entries.filter((e) => e.deal.ending && e.deal.level === "NHL").sort((a, b) => b.deal.ovr - a.deal.ovr);
  const heavy = entries.filter((e) => e.deal.value === "bad").sort((a, b) => b.deal.hit - a.deal.hit).slice(0, 5);
  const good = entries.filter((e) => e.deal.value === "good" && e.deal.level === "NHL" && !e.deal.ending).sort((a, b) => b.deal.ovr - a.deal.ovr).slice(0, 5);
  const list = (rows, line) => (
    <ul>
      {rows.map((e) => (
        <li key={playerKey(e.row)}>
          <button type="button" onClick={() => onPick(e.row)}>
            <PlayerHeadshot player={buildHeadshotPlayer(e.row)} size="sm" className="ctr-face" />
            <span><b>{e.row.name}</b><small>{line(e)}</small></span>
            <b className={`ctr-ovr tone-${ovrPopTone(e.deal.ovr)}`}>{e.deal.ovr}</b>
          </button>
        </li>
      ))}
    </ul>
  );
  return (
    <aside className="ctr-side">
      <section className="ctr-todo">
        <h2>Deals ending this year</h2>
        <p>{ending.length ? "Sign them before July or you can lose them." : "Nobody on the NHL roster. Nice work."}</p>
        {list(ending.slice(0, 8), (e) => (safeNum(e.row.player_ask_aav_m) > 0 ? `${e.deal.rights}. Wants ${formatMoneyM(e.row.player_ask_aav_m)} for ${yearsWord(safeNum(e.row.requested_term, 1))}` : `${e.deal.rights}. Makes ${formatMoneyM(e.deal.hit)}`))}
      </section>
      {heavy.length ? (
        <section className="ctr-todo is-heavy">
          <h2>Paid too much</h2>
          {list(heavy, (e) => `${formatMoneyM(e.deal.hit)} for ${yearsWord(Math.max(1, e.deal.left))} more`)}
        </section>
      ) : null}
      {good.length ? (
        <section className="ctr-todo is-deals">
          <h2>Your best bargains</h2>
          {list(good, (e) => `${formatMoneyM(e.deal.hit)} for ${yearsWord(e.deal.left)} more`)}
        </section>
      ) : null}
    </aside>
  );
}

function CapTab({ snap, entries, committed, startYear }) {
  const next = safeNum(snap.projected_next_year_upper_limit_m);
  const ceiling = safeNum(snap.upper_limit_m);
  const top = entries.filter((e) => e.deal.level === "NHL").sort((a, b) => b.deal.hit - a.deal.hit).slice(0, 8);
  const scale = Math.max(ceiling, next, ...committed, 1);
  const dead = [
    ["Buyouts", snap.buyout_cap_hit_m],
    ["Salary kept in trades", snap.retained_salary_m],
    ["Players buried in the minors", snap.buried_cap_hit_m],
    ["Other", snap.other_dead_cap_m],
  ];
  const deadTotal = dead.reduce((sum, [, v]) => sum + safeNum(v), 0);
  const warnings = safeArray(snap.warnings).slice(0, 5);
  return (
    <div className="ctr-cap">
      <section className="ctr-sheet ctr-years">
        <h2>Money already promised</h2>
        <p>What your NHL deals cost in each season, next to the cap ceiling.</p>
        <ol>
          {committed.map((total, i) => {
            const limit = i === 0 ? ceiling : next || ceiling;
            return (
              <li key={i}>
                <b>{formatMoneyM(total)}</b>
                <span style={{ "--full": `${(limit / scale) * 100}%` }}><i style={{ height: `${Math.min(100, (total / scale) * 100)}%` }} className={total > limit ? "is-over" : ""} /></span>
                <strong>{seasonName(startYear + i)}</strong>
                <small>{total > limit ? `${formatMoneyM(total - limit)} over` : `${formatMoneyM(limit - total)} free`}</small>
              </li>
            );
          })}
        </ol>
        {next ? <p>Next season's ceiling is {formatMoneyM(next)}. Later seasons use the same number until the league sets them.</p> : null}
      </section>
      <section className="ctr-sheet">
        <h2>Biggest cap hits</h2>
        <ul className="ctr-top8">
          {top.map(({ row, deal }) => (
            <li key={playerKey(row)}>
              <PlayerHeadshot player={buildHeadshotPlayer(row)} size="sm" className="ctr-face" />
              <span><b>{row.name}</b><i style={{ width: `${(deal.hit / Math.max(0.1, top[0].deal.hit)) * 100}%` }} /></span>
              <b>{formatMoneyM(deal.hit)}</b>
            </li>
          ))}
        </ul>
      </section>
      <section className="ctr-sheet">
        <h2>Dead money</h2>
        <p>{deadTotal > 0 ? `${formatMoneyM(deadTotal)} of cap goes to players who aren't helping you.` : "None. Every dollar is on the ice."}</p>
        <dl className="ctr-facts">{dead.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{formatMoneyM(safeNum(v))}</dd></div>)}</dl>
        {warnings.length ? <><h2>Watch out</h2><ul className="ctr-warn">{warnings.map((w) => <li key={w}>{w}</li>)}</ul></> : null}
      </section>
      <div className="ctr-sheet ctr-growth"><CapGrowthPanel /></div>
    </div>
  );
}

/** The strip under the top bar: how much is left, where it went, and how full each roster is. */
function CapStrip({ snap, team, entries, slots, teamLogo }) {
  const space = safeNum(snap.usable_cap_space_m ?? team.cap_space);
  const hit = safeNum(snap.total_cap_hit_m ?? team.cap_hit);
  const limit = safeNum(snap.upper_limit_m, hit + Math.max(space, 0));
  const spent = POSITION_GROUPS.map((g) => ({
    ...g,
    total: entries.filter((e) => e.deal.level === "NHL" && !e.deal.onIr && positionGroup(e.row) === g.id).reduce((sum, e) => sum + e.deal.charge, 0),
  }));
  const other = Math.max(0, hit - spent.reduce((sum, g) => sum + g.total, 0));
  const parts = [...spent, { id: "other", label: "Other", total: other }, { id: "free", label: "Free", total: Math.max(0, limit - hit) }].filter((g) => g.total > 0.05);
  const whole = Math.max(limit, hit, 1);
  const hurt = entries.filter((e) => e.deal.level === "NHL" && e.deal.onIr).reduce((sum, e) => sum + e.deal.charge, 0);
  const gauges = slots ? [["Contracts", slots.spc], ["NHL", slots.nhl], ["AHL", slots.ahl], ["ECHL", slots.echl]].filter(([, s]) => s) : [];
  return (
    <section className="ctr-strip" aria-label="Salary cap">
      {teamLogo ? <img className="ctr-strip__logo" src={teamLogo} alt="" /> : null}
      <div className={`ctr-strip__space${space < 0 ? " is-over" : ""}`}>
        <Pix name="coins" />
        <div><strong>{formatMoneyM(Math.abs(space))}</strong><span>{space < 0 ? "over the cap" : "to spend"}</span></div>
      </div>
      <div className="ctr-strip__bar">
        <p>{formatMoneyM(hit)} spent of {formatMoneyM(limit)}</p>
        <div role="img" aria-label={parts.map((g) => `${g.label} ${formatMoneyM(g.total)}`).join(", ")}>
          {parts.map((g) => <i key={g.id} className={`is-${g.id}`} style={{ width: `${(g.total / whole) * 100}%` }} />)}
        </div>
        <ul>{parts.map((g) => <li key={g.id} className={`is-${g.id}`}>{g.label} <b>{moneyShort(g.total)}</b></li>)}</ul>
        {hurt > 0.05 ? <small>{moneyShort(hurt)} on injured reserve doesn't count right now.</small> : null}
      </div>
      <dl className="ctr-strip__slots">
        {gauges.map(([name, s]) => (
          <div key={name} className={s.used > s.limit ? "is-over" : s.used === s.limit ? "is-full" : ""}>
            <dt>{name}</dt><dd>{s.used}<small>/{s.limit}</small></dd>
            <small>{s.used > s.limit ? `${s.used - s.limit} too many` : s.used === s.limit ? "Full" : `${s.limit - s.used} open`}</small>
          </div>
        ))}
      </dl>
    </section>
  );
}

function assignStatLine(p) {
  const st = p?.season_stats || p?.minor_season || {};
  const gp = Number(st.gp ?? st.games ?? 0);
  const goalie = String(p?.position || "").toUpperCase().startsWith("G");
  let line = "No games yet";
  if (gp > 0 && goalie) {
    const sv = st.sv_pct ?? st.save_pct ?? st.sv;
    const svTxt = sv == null || !Number.isFinite(Number(sv))
      ? ""
      : Number(sv) > 1
        ? Number(sv).toFixed(1)
        : Number(sv).toFixed(3);
    line = `${gp} GP${svTxt ? ` · ${svTxt} SV%` : ""}`;
  } else if (gp > 0) {
    const g = Number(st.g ?? st.goals ?? 0);
    const a = Number(st.a ?? st.assists ?? 0);
    const pts = st.pts != null ? Number(st.pts) : g + a;
    line = `${g}G ${a}A ${pts}P · ${gp} GP`;
  }
  const warRaw = st.war ?? p?.war;
  const war = warRaw != null && Number.isFinite(Number(warRaw)) ? Number(warRaw) : null;
  return { line, war };
}

function patchRosterBrowser(browser, teamId, moves) {
  if (!browser || !moves?.length) return browser;
  const wanted = new Map(moves.map((m) => [String(m.id), m.dest]));
  const held = {};
  const organizations = (browser.organizations || []).map((org) => {
    const next = { ...org };
    ["nhl", "ahl", "echl"].forEach((key) => {
      next[key] = (org[key] || []).filter((p) => {
        const pid = String(p.id || p.player_id || "");
        if (!wanted.has(pid)) return true;
        held[pid] = p;
        return false;
      });
    });
    return next;
  });
  const tid = String(teamId || "");
  const org = organizations.find((o) => String(o.team_id) === tid) || organizations[0];
  if (org) {
    moves.forEach((m) => {
      const player = held[String(m.id)];
      if (!player || !m.dest || !Array.isArray(org[m.dest])) return;
      org[m.dest] = [...org[m.dest], { ...player, counts_active: m.dest === "nhl" }];
    });
  }
  return { ...browser, organizations };
}

export function AssignmentDesk({ franchiseState, teamId, onMoved, setFranchiseState, hydrateFranchiseHeavyState }) {
  const org = resolveUserOrganization(franchiseState, teamId);
  const nhl = safeArray(org?.nhl);
  const ahl = safeArray(org?.ahl);
  const [picked, setPicked] = useState({});
  const [busy, setBusy] = useState(false);
  const [note, setNote] = useState("");
  const [error, setError] = useState("");

  useEffect(() => {
    if (franchiseState?.roster_browser?.organizations?.length) return undefined;
    hydrateFranchiseHeavyState?.({
      includeRosterBrowser: true,
      includeDraftClassRankings: false,
      includeDraftClassHud: false,
      forceRosterBrowser: true,
    });
    return undefined;
  }, [franchiseState?.roster_browser, hydrateFranchiseHeavyState]);

  const toggle = (id) => setPicked((prev) => ({ ...prev, [id]: !prev[id] }));
  const chosenOf = (rows) => rows.filter((p) => picked[String(p.id || p.player_id)]);
  const nhlCount = activeRosterCount(nhl, org?.cap_summary?.active_roster_count);
  const overLimit = nhlCount > NHL_ROSTER_LIMIT;
  const rosterFull = nhlCount >= NHL_ROSTER_LIMIT;
  const downPicked = chosenOf(nhl);
  const upPicked = chosenOf(ahl);
  const tooMany = nhlCount + upPicked.length > NHL_ROSTER_LIMIT;

  const applyMoves = async (players, action) => {
    const failed = [];
    const done = [];
    const needWaivers = [];
    for (const p of players) {
      const id = String(p.id || p.player_id);
      const result = await moveRosterPlayer({ player_id: id, action });
      if (!result?.ok && result?.requires_waivers) needWaivers.push(p);
      else if (!result?.ok) failed.push(`${p.name || id}: ${result?.reason || "failed"}`);
      else done.push({ player: p, result });
    }
    if (needWaivers.length) {
        const names = needWaivers.map((p) => p.name || "Player").join(", ");
        const ok = await gameConfirm(
          `${names} ${needWaivers.length === 1 ? "is" : "are"} waiver eligible. Sending ${needWaivers.length === 1 ? "him" : "them"} down puts ${needWaivers.length === 1 ? "him" : "them"} on waivers. Another club can claim ${needWaivers.length === 1 ? "him" : "them"}.`,
          { title: "Waiver eligible", confirmLabel: "Place on waivers" }
        );
        if (ok) {
          for (const p of needWaivers) {
            const id = String(p.id || p.player_id);
            const result = await moveRosterPlayer({ player_id: id, action, confirm_waivers: true });
            if (!result?.ok) failed.push(`${p.name || id}: ${result?.reason || "failed"}`);
            else done.push({ player: p, result });
          }
        }
    }
    return { failed, done };
  };

  const publish = (entries) => {
    const moves = entries.filter(({result}) => result?.moved !== "on_waivers").map(({ player, result }) => {
      const id = String(player.id || player.player_id);
      const moved = String(result?.moved || "");
      const dest = moved.includes("to_nhl") ? "nhl" : moved.includes("to_ahl") ? "ahl" : null;
      return { id, dest };
    });
    if (typeof setFranchiseState === "function") {
      setFranchiseState((prev) => (
        prev?.roster_browser
          ? { ...prev, roster_browser: patchRosterBrowser(prev.roster_browser, teamId, moves) }
          : prev
      ));
    }
    hydrateFranchiseHeavyState?.({
      includeRosterBrowser: true,
      includeDraftClassRankings: false,
      includeDraftClassHud: false,
      forceRosterBrowser: true,
    });
    if (typeof onMoved === "function") onMoved();
  };

  const run = async (rows, action, doneLabel) => {
    const chosen = chosenOf(rows);
    if (!chosen.length) return;
    if (action === "call_up_ahl" && tooMany) {
      setError("Too few active spots. Select fewer players, send someone down or swap.");
      return;
    }
    setBusy(true);
    setError("");
    setNote("");
    try {
      const { failed, done } = await applyMoves(chosen, action);
      if (done.length) setPicked({});
      if (failed.length) setError(failed.join(" · "));
      else if (!done.length) setError("Nobody moved.");
      else setNote(`${doneLabel} finished.`);
      if (done.length) publish(done);
    } catch (err) {
      setError(err?.message || "Move failed");
    } finally {
      setBusy(false);
    }
  };

  const swapSelected = async () => {
    if (!downPicked.length || !upPicked.length || nhlCount - downPicked.length + upPicked.length > NHL_ROSTER_LIMIT) {
      setError("That would put you over 23. Send down one more or call up one fewer.");
      return;
    }
    setBusy(true);
    setError("");
    setNote("");
    try {
      const sent = await applyMoves(downPicked, "send_down_ahl");
      const gone = sent.done.filter(({result}) => result?.moved !== "on_waivers").length;
      const room = Math.max(0, NHL_ROSTER_LIMIT - nhlCount + gone);
      const callUps = upPicked.slice(0, room);
      const called = room ? await applyMoves(callUps, "call_up_ahl") : { failed: [], done: [] };
      const failed = [...sent.failed, ...called.failed];
      if (sent.done.length || called.done.length) setPicked({});
      if (failed.length) setError(failed.join(" · "));
      else if (!called.done.length) setError(sent.done.length ? "He left the NHL roster, but the call-up did not land." : "Nobody moved.");
      else setNote(`Swapped ${called.done.length}.`);
      if (sent.done.length || called.done.length) publish([...sent.done, ...called.done]);
    } catch (err) {
      setError(err?.message || "Swap failed");
    } finally {
      setBusy(false);
    }
  };

  const canSwap = downPicked.length > 0 && upPicked.length > 0;
  const after = nhlCount - downPicked.length + upPicked.length;
  const go = canSwap
    ? { label: `Swap ${downPicked.length === 1 && upPicked.length === 1 ? "them" : "players"}`, title: "Swap the checked NHL and AHL players", off: after > NHL_ROSTER_LIMIT, run: swapSelected }
    : upPicked.length
      ? { label: `Call up ${upPicked.length}`, title: "Call the checked AHL players up", off: tooMany, run: () => run(ahl, "call_up_ahl", "Call up") }
      : { label: downPicked.length ? `Send down ${downPicked.length}` : "Pick players first", title: "Send the checked NHL players to the AHL", off: !downPicked.length, run: () => run(nhl, "send_down_ahl", "Send down") };
  const namesOf = (rows) => rows.map((p) => p.name || "Player").join(", ");

  const column = (title, sub, rows, tone) => (
    <section className={`ctr-sheet ctr-list is-${tone}`}>
      <header><h2>{title}</h2><p>{sub}</p></header>
      {POSITION_GROUPS.map((g) => {
        const group = rows.filter((p) => positionGroup(p) === g.id).sort((a, b) => safeNum(b.ovr ?? b.overall) - safeNum(a.ovr ?? a.overall));
        if (!group.length) return null;
        return (
          <React.Fragment key={g.id}>
            <h3 className={`ctr-band is-${g.id}`}><span>{g.label}</span><small>{group.length}</small></h3>
            <div className="ctr-mini">
              {group.map((p) => {
                const id = String(p.id || p.player_id);
                const on = Boolean(picked[id]);
                const contract = p.contract || {};
                const hit = safeNum(contract.aav ?? contract.cap_hit ?? p.aav_m ?? p.aav);
                const stats = assignStatLine(p);
                const ovr = Math.round(safeNum(p.ovr ?? p.overall));
                const hurt = /^(IR|LTIR)$/i.test(String(p.status || "")) || p.on_ir || p.on_ltir;
                return (
                  <button
                    key={id}
                    type="button"
                    role="checkbox"
                    aria-checked={on}
                    aria-label={on ? `Remove ${p.name || "player"}` : `Select ${p.name || "player"}`}
                    className={`ctr-man${on ? " is-on" : ""}`}
                    onClick={() => toggle(id)}
                  >
                    <PlayerHeadshot player={buildHeadshotPlayer(p)} size="sm" className="ctr-face" />
                    <span>
                      <b>{p.name || "Player"}</b>
                      <small>{[p.position, p.age ? `age ${p.age}` : "", hit ? formatMoneyM(hit) : "", hurt ? "injured" : ""].filter(Boolean).join(", ")}</small>
                      <small>{stats.line}</small>
                    </span>
                    <b className={`ctr-ovr tone-${ovrPopTone(ovr)}`}>{ovr || ""}</b>
                    <em className={p.waiver_exempt === false ? "is-risk" : ""}>{on ? (tone === "nhl" ? "Going down" : "Coming up") : tone === "nhl" ? (p.waiver_exempt ? "Safe to send" : p.waiver_exempt === false ? "Needs waivers" : "") : ""}</em>
                  </button>
                );
              })}
            </div>
          </React.Fragment>
        );
      })}
      {!rows.length ? <p className="ctr-none">Nobody here.</p> : null}
    </section>
  );

  return (
    <div className="ctr-moves">
      <div className={`ctr-dock${overLimit ? " is-over" : ""}`}>
        <Pix name="bus" />
        <div>
          <b>
            {!downPicked.length && !upPicked.length
              ? overLimit ? `Send down ${nhlCount - NHL_ROSTER_LIMIT}. You're over the limit of ${NHL_ROSTER_LIMIT}.` : "Click the players you want to move"
              : [downPicked.length ? `Down: ${namesOf(downPicked)}` : "", upPicked.length ? `Up: ${namesOf(upPicked)}` : ""].filter(Boolean).join(". ")}
          </b>
          <small>
            NHL roster {nhlCount} of {NHL_ROSTER_LIMIT}
            {downPicked.length || upPicked.length ? `, ${after} after this move` : rosterFull && !overLimit ? ". Send someone down to call someone up" : ""}
            {after > NHL_ROSTER_LIMIT && upPicked.length ? ". That's too many" : ""}
          </small>
        </div>
        {downPicked.length || upPicked.length ? <button type="button" className="ctr-alt" disabled={busy} onClick={() => setPicked({})}>Clear</button> : null}
        <button type="button" className="ctr-go" title={go.title} disabled={busy || go.off} onClick={go.run}>{busy ? "Moving..." : go.label}</button>
      </div>
      {note ? <p className="ctr-note" role="status">{note}</p> : null}
      {error ? <p className="ctr-note is-bad" role="alert">{error}</p> : null}
      <div className="ctr-two">
        {column("NHL", "\"Needs waivers\" means another club can claim him on the way down.", nhl, "nhl")}
        {column("AHL", "Click a player to call him up.", ahl, "ahl")}
      </div>
      {!franchiseState?.roster_browser?.organizations?.length ? <p className="ctr-none">Loading the rosters...</p> : null}
    </div>
  );
}

export default function CapLedger() {
  const [plotPid, setPlotPid] = useState("");
  const [hearing, setHearing] = useState("");
  const [plotMode, setPlotMode] = useState("");
  const {
    franchiseState,
    setScreen,
    setCapLedgerTab,
    capLedgerTab,
    refreshFranchise,
    setFranchiseState,
    hydrateFranchiseHeavyState,
    pendingPromiseNav,
    setPendingPromiseNav,
  } = useGameUI();

  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [selected, setSelected] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [note, setNote] = useState("");
  const [sheetDraft, setSheetDraft] = useState({ aav_m: "2.000", years: "4" });
  const [negotiateRow, setNegotiateRow] = useState(null);
  const [negoSigned, setNegoSigned] = useState(false);
  const closeNegotiation = () => {
    setNegotiateRow(null);
    if (negoSigned) {
      setNegoSigned(false);
      setSelected(null);
    }
  };

  const tab =
    capLedgerTab === "salaryCap"
      ? "cap"
      : capLedgerTab === "decisions"
        ? "ledger"
      : capLedgerTab === "freeAgency" || capLedgerTab === "freeAgents"
        ? "freeAgents"
      : capLedgerTab === "rfa" || capLedgerTab === "offerSheets"
        ? "rfa"
      : capLedgerTab === "contracts"
        ? "ledger"
        : capLedgerTab === "cap"
          ? "cap"
          : capLedgerTab || "ledger";
  // RFA offers only exist in the summer. The rest of the year the tab stays away.
  const rfaCount = safeArray(data?.rfa_rights).length + safeArray(data?.offer_sheet_targets).length + safeArray(data?.pending_offer_sheets).length;
  const view = tab === "rfa" && data && !rfaCount ? "upcoming" : tab;

  const loadData = useCallback(async (opts = {}) => {
    const silent = Boolean(opts.silent);
    if (!silent) {
      setLoading(true);
    }
    setError("");

    try {
      const payload = await getContractOffice();
      setData(payload);
    } catch (e) {
      setError(String(e?.message || "Contract office unavailable"));

      const snap = franchiseState?.team?.cap_snapshot;

      if (snap) {
        setData({
          ok: true,
          cap_snapshot: snap,
          team: franchiseState.team,
          contracts: [],
          expiring: [],
          rfa_rights: [],
          buyout_candidates: [],
          cap_casualty_candidates: [],
        });
      }
    } finally {
      if (!silent) {
        setLoading(false);
      }
    }
  }, [franchiseState?.stats_revision, franchiseState?.session_id]);

  useEffect(() => {
    loadData();
  }, [loadData]);

  // Free agency lives on the wire screen; old deep links to the tab go there.
  useEffect(() => {
    if (tab === "freeAgents" && typeof setScreen === "function") setScreen(SCREENS.FREE_AGENCY);
  }, [tab, setScreen]);

  const snap = getCapSnap(data || {});
  const team = data?.team || franchiseState?.team || {};
  const seasonLabel = data?.season ? String(data.season) : "";
  const orgTeamId = data?.team_id || team?.id || franchiseState?.team?.id || franchiseState?.user_team_id;
  const rosterById = useMemo(() => {
    const org = resolveUserOrganization(franchiseState, orgTeamId);
    return new Map(["nhl", "ahl", "echl"].flatMap((key) => safeArray(org?.[key]).map((p) => [playerKey(p), p])));
  }, [franchiseState, orgTeamId]);
  const hasRosters = Boolean(franchiseState?.roster_browser?.organizations?.length);
  useEffect(() => {
    if (hasRosters) return;
    hydrateFranchiseHeavyState?.({ includeRosterBrowser: true, includeDraftClassRankings: false, includeDraftClassHud: false, forceRosterBrowser: true });
  }, [hasRosters, hydrateFranchiseHeavyState]);

  useEffect(() => {
    if (!selected && !negotiateRow) return;
    if (!selected && negotiateRow) {
      setNegotiateRow(null);
    }
  }, [selected, negotiateRow]);
  const teamLogo = resolveFranchiseTeamLogo(team, team.name);
  const slotSummary = useMemo(
    () => buildRosterSlotSummary(franchiseState, snap, data?.team_id || team?.id),
    [franchiseState, snap, data?.team_id, team?.id],
  );

  // RFA rights (qualified or not) are still your players, so they sit with the signed deals.
  const entries = useMemo(() => {
    const signed = safeArray(data?.contracts);
    const seen = new Set(signed.map(playerKey));
    return [...signed, ...safeArray(data?.rfa_rights).filter((r) => !seen.has(playerKey(r)))].map((row) => ({ row, deal: dealOf(row, rosterById) }));
  }, [data?.contracts, data?.rfa_rights, rosterById]);
  const startYear = useMemo(() => {
    const votes = {};
    entries.forEach(({ row, deal }) => {
      const year = safeNum(row.expiry_year ?? row.expiryYear) - deal.left;
      if (deal.left > 0 && year > 2000) votes[year] = (votes[year] || 0) + 1;
    });
    const best = Object.entries(votes).sort((a, b) => b[1] - a[1])[0];
    return best ? Number(best[0]) : parseInt(seasonLabel, 10) || new Date().getFullYear();
  }, [entries, seasonLabel]);
  const committed = useMemo(
    () => Array.from({ length: YEARS_SHOWN }, (_, i) => entries
      .filter(({ deal }) => deal.level === "NHL")
      .reduce((sum, { deal }) => sum + (i < deal.left ? (i === 0 && deal.onIr ? 0 : deal.charge) : i < deal.left + deal.extYears ? deal.extHit : 0), 0)),
    [entries],
  );
  const ceiling = safeNum(snap.upper_limit_m);
  const pickedId = selected ? playerKey(selected) : "";
  const pickedEntry = entries.find((e) => playerKey(e.row) === pickedId) || (selected ? { row: selected, deal: dealOf(selected, rosterById) } : null);

  const handleAction = async (action, row) => {
    const pid = row.player_id || row.id;

    if (!pid) {
      setError("Missing player id");
      return;
    }
    if (action === "arbitration-settle") {
      setHearing(String(pid));
      return;
    }
    if (action === "cap-plot" || action === "cap-frame") {
      setPlotMode(action === "cap-frame" ? "frame" : "");
      setPlotPid(String(pid));
      return;
    }

    if (action === "buyout" || action === "release-rights" || action === "waive") {
      const sure = await gameConfirm(`${row.name || "Player"}: ${actionHint(action, row) || "This can't be undone."}`, {
        title: action === "buyout" ? "Buy him out?" : action === "waive" ? "Put him on waivers?" : "Let him go?",
        confirmLabel: action === "buyout" ? "Buy him out" : action === "waive" ? "Waive him" : "Let him go",
      });
      if (!sure) return;
    }
    setBusy(true);
    setError("");

    try {
      let result;
      const base = { player_id: pid };

      if (isNegotiateAction(action)) {
        setBusy(false);
        return;
      }
      if (action === "qualify-rfa") {
        result = await qualifyRfa(base);
      } else if (action === "release-rights") {
        result = await releaseRfaRights(base);
      } else if (action === "buyout") {
        result = await buyoutContract(base);
      } else if (action === "waive") {
        result = await waiveContract(base);
      } else if (action === "bury") {
        result = await buryContract(base);
      } else if (action === "arbitration-file") {
        result = await fileArbitration({
          ...base,
          player_ask_m: safeNum(row.player_ask_m || row.requested_cap_hit || row.qualifying_offer_aav_m, 1) * 1.15,
        });
      } else if (action === "match-offer-sheet") {
        result = await matchOfferSheet(base);
      } else if (action === "decline-offer-sheet") {
        result = await declineOfferSheet(base);
      }

      if (result?.office) {
        setData(result.office);
      } else {
        await loadData();
      }

      if (!result?.ok && result?.reason) {
        setError(result.reason);
      }

      if (result?.ok) {
        setSelected(null);
      }
    } catch (e) {
      setError(String(e?.message || "Action failed"));
    } finally {
      setBusy(false);
    }
  };

  const handleFileOfferSheet = async (row, draft) => {
    const pid = row.player_id || row.id;
    if (!pid || !row.rights_team_id) {
      setError("Missing offer-sheet target");
      return;
    }
    setBusy(true);
    setError("");
    try {
      const result = await submitOfferSheet({
        player_id: pid,
        rights_team_id: row.rights_team_id,
        aav_m: safeNum(draft.aav_m, 2),
        years: Math.max(1, safeNum(draft.years, 4)),
      });
      if (result?.office) setData(result.office);
      else await loadData();
      if (!result?.ok && result?.reason) setError(result.reason);
      else setSelected(null);
    } catch (e) {
      setError(String(e?.message || "Offer sheet failed"));
    } finally {
      setBusy(false);
    }
  };

  const handleResolveSheet = async (decision, sheet) => {
    const pid = sheet.player_id;
    if (!pid) return;
    setBusy(true);
    setError("");
    try {
      const result =
        decision === "match"
          ? await matchOfferSheet({ player_id: pid })
          : await declineOfferSheet({ player_id: pid });
      if (result?.office) setData(result.office);
      else await loadData();
      if (!result?.ok && result?.reason) setError(result.reason);
    } catch (e) {
      setError(String(e?.message || "Offer sheet resolution failed"));
    } finally {
      setBusy(false);
    }
  };


  const [clubFile, setClubFile] = useState("");
  const selectTab = (id) => {
    setSelected(null);
    setCapLedgerTab(id);
  };

  const handleBack = () => {
    if (typeof setScreen === "function") {
      setScreen(SCREENS.HUB);
    }
  };

  const tabs = TABS.filter((t) => t.id !== "rfa" || rfaCount).map((t) => (t.id === "rfa" ? { ...t, count: rfaCount } : t));

  return (
    <>
    <div className="ctr-root">
      <header className="ctr-top">
        <button type="button" className="ctr-hub" onClick={handleBack}>◀ Hub</button>
        <h1>Contracts</h1>
        <nav aria-label="Contract pages">
          {tabs.map((t) => (
            <button key={t.id} type="button" className={view === t.id ? "is-on" : ""} aria-current={view === t.id ? "page" : undefined} onClick={() => selectTab(t.id)}>
              {t.label}{t.count ? <i>{t.count}</i> : null}
            </button>
          ))}
        </nav>
        <DeskButton name="planner">Four-year plan</DeskButton>
        <OfficeButton tabs={["org", "sale", "agents"]}>Budget</OfficeButton>
      </header>

      <main className="ctr-page">
        {pendingPromiseNav?.screen === "cap_ledger" ? (
          <p className="ctr-note">{pendingPromiseNav.label || "You promised someone a contract talk."}<button type="button" onClick={() => setPendingPromiseNav?.(null)}>Got it</button></p>
        ) : null}
        {note ? <p className="ctr-note" role="status">{note}<button type="button" onClick={() => setNote("")}>Got it</button></p> : null}
        {error ? <p className="ctr-note is-bad" role="alert">{error}<button type="button" onClick={() => setError("")}>Got it</button></p> : null}

        {data && view !== "clubs" ? <CapStrip snap={snap} team={team} entries={entries} slots={slotSummary} teamLogo={teamLogo} /> : null}
        {loading && !data ? <p className="ctr-none">Loading contracts...</p> : null}

        {data && view === "ledger" ? (
          <div className="ctr-split">
            <LedgerTab entries={entries} committed={committed} startYear={startYear} ceiling={ceiling} pickedId={pickedId} onPick={(row) => { setSelected(row); setNegotiateRow(null); }} />
            {pickedEntry ? (
                <ContractActionPanel
                  row={pickedEntry.row}
                  deal={pickedEntry.deal}
                  startYear={startYear}
                  ceiling={ceiling}
                  onClose={() => setSelected(null)}
                  onAction={handleAction}
                  busy={busy}
                  onOpenNegotiate={setNegotiateRow}
                  onRosterMoved={() => loadData()}
                />
            ) : <ContractToDo entries={entries} onPick={setSelected} />}
          </div>
        ) : null}
        {data && view === "clubs" ? (
          <>
            <LeagueContracts rev={franchiseState?.stats_revision} onOpen={setClubFile} />
            {clubFile ? (
              <React.Suspense fallback={null}>
                <AnyPlayerDossierLazy playerId={clubFile} seed={null} franchiseState={franchiseState} onClose={() => setClubFile("")} />
              </React.Suspense>
            ) : null}
          </>
        ) : null}
        {data && view === "upcoming" ? (
          <UpcomingFreeAgentsTab key={tab} franchiseState={franchiseState} statsRevision={franchiseState?.stats_revision} startRights={tab === "rfa" ? "rfa" : "all"} />
        ) : null}
        {data && view === "assignments" ? (
          <AssignmentDesk
            franchiseState={franchiseState}
            teamId={orgTeamId}
            setFranchiseState={setFranchiseState}
            hydrateFranchiseHeavyState={hydrateFranchiseHeavyState}
            onMoved={() => loadData({ silent: true })}
          />
        ) : null}
        {data && view === "rfa" ? (
          <div className={pickedEntry && !pickedEntry.row.rights_team_id ? "ctr-split" : ""}>
            <RfaSheetsTab data={data} onSelect={setSelected} selectedId={selected?.player_id || selected?.id} sheetDraft={sheetDraft} setSheetDraft={setSheetDraft} onFileSheet={handleFileOfferSheet} onResolveSheet={handleResolveSheet} busy={busy} />
            {pickedEntry && !pickedEntry.row.rights_team_id ? (
                <ContractActionPanel
                  row={pickedEntry.row}
                  deal={pickedEntry.deal}
                  startYear={startYear}
                  ceiling={ceiling}
                  onClose={() => setSelected(null)}
                  onAction={handleAction}
                  busy={busy}
                  onOpenNegotiate={setNegotiateRow}
                  onRosterMoved={() => loadData()}
                />
            ) : null}
          </div>
        ) : null}
        {data && view === "cap" ? <CapTab snap={snap} entries={entries} committed={committed} startYear={startYear} /> : null}
      </main>
    </div>

    {/* Talks and the plot room keep their own look, so they sit outside .ctr-root. */}
    {hearing ? <ArbitrationRoom playerId={hearing} onClose={() => { setHearing(""); loadData(); }} onDone={() => { setHearing(""); setSelected(null); loadData(); refreshFranchise?.(); }} /> : null}
    {plotPid || negotiateRow ? (
      <div className="game-screen cap-ledger-screen cap-office-screen cl-screen ctr-host">
        {plotPid ? (
          <CapPlotRoom key={`${plotPid}:${plotMode}`} playerId={plotPid} mode={plotMode} onClose={() => setPlotPid("")} onDone={() => refreshFranchise?.()} />
        ) : null}
        {negotiateRow ? (
                <NegotiationRoom
                  kicker={`Extension · ${seasonLabel || "Contracts"}`}
                  title="Contract talks"
                  onClose={() => !busy && closeNegotiation()}
                >
                  <CapContractNegotiation
                    row={negotiateRow}
                    capSnapshot={snap}
                    nextYearProjection={data?.nextYearProjection || {}}
                    signingBonusElig={data?.signing_bonus || {}}
                    seasonLabel={seasonLabel}
                    busy={busy}
                    onBusy={(v) => setBusy(Boolean(v))}
                    onBack={closeNegotiation}
                    onResult={(result, meta) => {
                      if (meta?.preview) {
                        if (!result?.ok && result?.reason) setError(result.reason);
                        return;
                      }
                      const st = String(result?.status || "").toLowerCase();
                      if (result?.office) setData(result.office);
                      else if (result?.re_sign || result?.contracts) {
                        setData((prev) =>
                          prev
                            ? {
                                ...prev,
                                re_sign: result.re_sign || result.contracts,
                                contracts: result.contracts || result.re_sign,
                              }
                            : prev,
                        );
                      } else if (meta?.simDay || st === "pending" || st === "countered" || st === "rejected") {
                        loadData({ silent: true });
                      } else if (result?.ok) {
                        loadData({ silent: true });
                      }
                      const spoken =
                        result?.player_response?.feedback ||
                        result?.evaluation?.agent_dialogue ||
                        result?.message ||
                        result?.reason ||
                        "";
                      if (st === "countered" || st === "rejected" || st === "pending") {
                        setError("");
                        setNote(
                          spoken ||
                            (st === "pending"
                              ? "Offer is on the table. Sim a day to hear back."
                              : st === "countered"
                                ? "He countered. The new number is on the desk."
                                : "He turned the offer down."),
                        );
                        if (typeof refreshFranchise === "function") refreshFranchise();
                        return;
                      }
                      if (!result?.ok && result?.reason) setError(result.reason);
                      else if (result?.ok && (meta?.signed || st === "accepted")) {
                        const who = negotiateRow?.name || "Player";
                        const hit = result?.final_cap_hit ?? result?.evaluation?.aav_m;
                        setError("");
                        setNote(
                          result?.message ||
                            `${who} signed${hit != null ? ` at $${Number(hit).toFixed(2)}M` : ""}.`,
                        );
                        // The room stays open on its "Deal signed!" card; Continue closes it.
                        setNegoSigned(true);
                        if (typeof refreshFranchise === "function") refreshFranchise();
                      }
                    }}
                  />
                </NegotiationRoom>
        ) : null}
      </div>
    ) : null}
    </>
  );
}
