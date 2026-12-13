import React from "react";
import CinematicEventShell from "./shared/CinematicEventShell";
import AwardsNight from "./awardsNight/AwardsNight";
import DraftLotteryNight from "./draftLottery/DraftLotteryNight";
import ProspectDevelopmentMenu from "./prospectDevelopment/ProspectDevelopmentMenu";
import RetirementsBoard from "./retirements/RetirementsBoard";
import CapReportBoard from "./salaryCap/CapReportBoard";
import PlayerHeadshot from "../components/PlayerHeadshot";
import TeamLogoBadge from "../components/ui/TeamLogoBadge";
import { ensurePlayerHeadshotFields } from "../utils/playerHeadshots";
import { resolveFranchiseTeamLogo } from "../utils/teamLogos";
import CapContractNegotiation from "../components/contracts/CapContractNegotiation";
import NegotiationMeetingPanel, { InterestFactors } from "../components/contracts/NegotiationMeetingPanel";
import NegotiationRoom, { NegotiationTranscript, offerLine, openingLines, replyLine } from "../components/contracts/NegotiationRoom";
import { NegotiationScoutCard, NegotiationTactics } from "../components/contracts/NegotiationExtras";
import FaAnalyticsPanel from "../components/freeAgency/FaAnalyticsPanel";
import { EventMediaBar } from "../components/franchise/social/PlayerSocial";
import { getContractOffice, qualifyRfa, releaseRfaRights, evaluateContractOffer, prospectRightsDecision, previewElcOffer, submitElcOffer, fileArbitration, settleArbitration, matchOfferSheet, declineOfferSheet, submitOfferSheet, advanceFreeAgencyDay, simFreeAgencyToSeasonStart, advanceContractNegotiationDay, signFreeAgent, getFreeAgentDetail, getFreeAgencyDesk, getSocialFeed } from "../services/franchiseService";
import { useGameUI } from "../game/GameUIContext";
import { projectNegotiationCap } from "../utils/contractNegotiation";
import { formatMoney, formatPick, getPlayerName, getPlayerOverall, getPlayerPosition, pickFranchiseData, safeArray } from "./shared/eventHelpers";
import { getOverallModifierBadge } from "../utils/playerOverall";
import { ATTR_SEARCH_OPTIONS, attrLabel, attrValue, sizeLine } from "../screens/rosterRegister";

// Player file from any list (lazy: the roster screen's dossier is a big module).
const AnyPlayerDossierLazy = React.lazy(() =>
  import("../screens/RosterScreen").then((m) => ({ default: m.AnyPlayerDossier }))
);

function interestTone(v) {
  const n = Number(v);
  if (!Number.isFinite(n)) return "";
  return n >= 65 ? "is-hot" : n >= 45 ? "is-warm" : "is-cold";
}

function lastSeasonLine(p) {
  const s = p?.season_stats || p?.last_season || null;
  if (!s || typeof s !== "object") return "";
  const gp = Number(s.gp || 0);
  if (!gp) return "";
  if (String(getPlayerPosition(p)).toUpperCase() === "G") {
    const sv = Number(s.sv_pct ?? s.save_pct);
    return `${gp} GP${Number.isFinite(sv) && sv > 0 ? ` · ${sv.toFixed(3).replace(/^0/, "")}` : ""}`;
  }
  const pts = Number(s.pts ?? (Number(s.g || 0) + Number(s.a || 0)));
  return `${gp} GP · ${Number(s.g || 0)}G ${Number(s.a || 0)}A · ${pts} PTS`;
}
import { flagApiUrl, resolveCountryCode } from "../utils/countryFlags";

function computeOfferCapHitM(aav, years, signingBonus = 0) {
  const y = Math.max(1, Number(years) || 1);
  return Math.round(((Number(aav) || 0) * y + (Number(signingBonus) || 0)) / y * 1000) / 1000;
}

function seasonLabel(franchiseState) {
  const y = franchiseState?.season_year || franchiseState?.seasonYear;
  return y ? `${y}–${Number(y) + 1}` : "";
}

function Card({ prefix, rank, title, details, active }) {
  const p = prefix;
  return (
    <article className={`${p}-card ${active ? "is-active" : ""}`}>
      {rank != null ? <div className={`${p}-card-rank`}>{rank}</div> : null}
      <div className={`${p}-card-body`}>
        <strong>{title}</strong>
        <div className={`${p}-card-details`}>
          {safeArray(details).map((d, i) => (
            <span key={i}>{d}</span>
          ))}
        </div>
      </div>
    </article>
  );
}

/** Accept / deny deal popup for re-sign, prospect rights, and free agency. */
function DealOutcomeModal({ prefix, deal, onClose }) {
  if (!deal) return null;
  const tone = deal.tone === "accept" ? "is-accept" : deal.tone === "deny" ? "is-deny" : "is-pending";
  return (
    <div className={`${prefix}-deal-overlay`} role="dialog" aria-modal="true" aria-labelledby={`${prefix}-deal-title`}>
      <div className={`${prefix}-deal-modal ${tone}`}>
        <p className={`${prefix}-deal-kicker`}>{deal.kicker || "Contract desk"}</p>
        <h3 id={`${prefix}-deal-title`}>{deal.title}</h3>
        {deal.player ? <p className={`${prefix}-deal-player`}>{deal.player}</p> : null}
        <p className={`${prefix}-deal-body`}>{deal.body}</p>
        {deal.terms ? <p className={`${prefix}-deal-terms`}>{deal.terms}</p> : null}
        <button type="button" className={`${prefix}-cta-btn`} onClick={onClose}>
          {deal.cta || "Got it"}
        </button>
      </div>
    </div>
  );
}

function formatDealTerms(result) {
  const aav = result?.aav_m ?? result?.contract?.aav_m ?? result?.signed_aav_m;
  const years = result?.years ?? result?.contract?.years ?? result?.signed_years;
  if (aav == null || years == null) return null;
  return `${formatMoney(aav)} × ${years}y`;
}

function buildDealOutcome(result, { playerName, contextLabel }) {
  if (!result) return null;
  const status = String(result.status || result.decision?.status || "").toLowerCase();
  const reason = String(result.reason || result.user_message || "").toLowerCase();
  const name = playerName || "Player";
  const terms = formatDealTerms(result);
  const feedback =
    result?.player_response?.feedback ||
    result?.decision?.message ||
    result?.acceptance?.message ||
    result?.message ||
    result?.reason ||
    "";

  if (
    status === "accepted" ||
    result.signed === true ||
    (result.ok && ["signed", "elc_signed", "rights_retained"].includes(status))
  ) {
    return {
      tone: "accept",
      kicker: contextLabel || "Deal desk",
      title: "Deal accepted",
      player: name,
      body: feedback || `${name} accepted your offer.`,
      terms,
      cta: "Continue",
    };
  }

  if (
    status === "rejected" ||
    status === "declined" ||
    reason === "prospect_declined" ||
    result?.decision?.accepted === false
  ) {
    return {
      tone: "deny",
      kicker: contextLabel || "Deal desk",
      title: "Deal declined",
      player: name,
      body: feedback || `${name} turned down the offer.`,
      terms,
      cta: "Close",
    };
  }

  if (status === "countered") {
    const counter = result?.player_response || result?.evaluation?.counter_offer || {};
    const cAav = counter.counter_cap_hit ?? counter.aav_m;
    const cYears = counter.counter_term ?? counter.years;
    return {
      tone: "deny",
      kicker: contextLabel || "Deal desk",
      title: "Offer rejected — counter",
      player: name,
      body: feedback || `${name} rejected your terms and sent a counter.`,
      terms:
        cAav != null && cYears != null
          ? `Counter: ${formatMoney(cAav)} × ${cYears}y`
          : terms,
      cta: "Review counter",
    };
  }

  return null;
}

export function AwardsEventMenu(props) {
  return <AwardsNight {...props} />;
}


export function RetirementsEventMenu({ franchiseState = {}, eventData = {}, onContinue, onBack }) {
  const raw = pickFranchiseData(franchiseState, eventData, ["retirements", "offseason.retirements"]);

  return (
    <RetirementsBoard
      franchiseState={franchiseState}
      retirees={raw}
      onContinue={onContinue}
      onBack={onBack}
    />
  );
}

export function DraftLotteryEventMenu(props) {
  return <DraftLotteryNight {...props} />;
}

export function DraftEventMenu({ franchiseState = {}, eventData = {}, onContinue, onBack }) {
  const prefix = "draft";
  const raw = pickFranchiseData(franchiseState, eventData, [
    "draft",
    "draft_board",
    "prospects",
    "offseason.draft",
  ]);
  const prospects = safeArray(raw?.prospects || raw?.board || raw);
  const userPick = raw?.current_pick || raw?.user_picks?.[0];
  String(franchiseState?.user_team_id || "");

  return (
    <CinematicEventShell
      prefix={prefix}
      phaseLabel="DRAFT FLOOR"
      titleVariant="floor"
      seasonLabel={seasonLabel(franchiseState)}
      title="DRAFT FLOOR"
      eyebrow="Prospects on the board"
      ctaLabel="Continue to Re-Sign Phase"
      tickerItems={["DRAFT FLOOR", "ON THE CLOCK", "NEXT GENERATION", "FRANCHISE PICKS"]}
      onContinue={onContinue}
      onBack={onBack}
      heroContent={
        userPick ? (
          <>
            <p className={`${prefix}-hero-name`}>Your pick #{userPick.pick ?? "—"}</p>
            <div className={`${prefix}-meta`}>
              <span className={`${prefix}-chip`}>{userPick.team_name || "On the clock"}</span>
            </div>
          </>
        ) : (
          <p className={`${prefix}-empty`}>Draft board loading</p>
        )
      }
      railTitle="Prospect Board"
      railContent={
        prospects.length ? (
          prospects.slice(0, 24).map((p, i) => (
            <Card
              key={i}
              prefix={prefix}
              rank={formatPick(p.rank ?? p.overall ?? i + 1)}
              title={getPlayerName(p)}
              details={[
                getPlayerPosition(p),
                p.age != null ? `Age ${p.age}` : null,
                p.league || p.league_name,
                p.potential != null ? `Pot ${p.potential}` : null,
                p.scout_grade || p.grade,
                p.risk,
              ].filter(Boolean)}
            />
          ))
        ) : (
          <p className={`${prefix}-empty`}>No prospects on board</p>
        )
      }
    />
  );
}

/* Re-signing desk: one GM decision at a time. Every row falls in one group, in this order. */
const RESIGN_GROUPS = [
  ["reply", "Needs your reply"],
  ["waiting", "Awaiting his answer"],
  ["open", "Available to negotiate"],
  ["done", "Settled"],
];

function resignPhase(row) {
  return String(row?.phase_status || row?.negotiation_status || row?.negotiation_state || "").toLowerCase();
}

function resignGroup(row) {
  const ph = resignPhase(row);
  if (ph === "countered" || row?.offer_sheet_pending || row?.pending_offer_sheet || row?.arbitration_filed) return "reply";
  if (ph === "pending" || row?.pending_offer) return "waiting";
  if (row?.phase_terminal || ["accepted", "released", "lapsed", "rejected"].includes(ph)) return "done";
  const acts = safeArray(row?.available_actions).map((a) => a.id);
  if (acts.includes("negotiate_extension") || acts.includes("qualify_rfa") || row?.can_qualify) return "open";
  return "done";
}

/** The one thing to do with this player right now (null when there is nothing to do). */
function resignNextStep(row) {
  const g = resignGroup(row);
  if (g === "reply") {
    if (row?.offer_sheet_pending || row?.pending_offer_sheet) return { key: "sheet", label: "Match offer sheet" };
    if (row?.arbitration_filed) return { key: "arb", label: "Settle arbitration" };
    return { key: "counter", label: "Review counter" };
  }
  if (g === "waiting") return { key: "view", label: "View submitted offer" };
  if (g === "open") {
    const acts = safeArray(row?.available_actions).map((a) => a.id);
    if (!acts.includes("negotiate_extension") && (row?.can_qualify || acts.includes("qualify_rfa"))) {
      return { key: "qualify", label: "Qualify RFA" };
    }
    return { key: "offer", label: "Make offer" };
  }
  return null;
}

function resignMoneyOrDash(v) {
  const n = Number(v);
  return Number.isFinite(n) && n > 0 ? formatMoney(n) : "—";
}

/** Plain-language timing: does this deal decide this summer, or start a year later? */
function resignWhen(row, seasonYear) {
  if (!row) return "—";
  const rights = String(row.expiry_status || row.expiry_type || "").toUpperCase();
  if (row.contract_status === "rfa_rights") return "RFA rights · decide this summer";
  if (resignIsThisJuly(row, seasonYear)) return `${rights || "UFA"} this offseason`;
  const sy = Number(seasonYear) || 0;
  const yrs = intOr(row.years_remaining, 0);
  if (yrs > 0 && sy) {
    const endY = sy + yrs;
    return `Signed through ${endY - 1}–${String(endY).slice(-2)} · extension would start ${endY}–${String(endY + 1).slice(-2)}`;
  }
  return row.expiry_year ? `Expires ${row.expiry_year}` : "—";
}

export function ReSignEventMenu({ franchiseState = {}, eventData = {}, onContinue, onBack }) {
  const prefix = "resign";
  const initial = pickFranchiseData(franchiseState, eventData, [
    "contracts",
    "re_sign",
    "offseason.expiring_contracts",
    "pending_free_agents",
  ]) || {};

  const [payload, setPayload] = React.useState(initial);
  const [loading, setLoading] = React.useState(!safeArray(initial?.contracts).length);
  // Open on the players who need a decision, not the whole signed roster.
  const [filter, setFilter] = React.useState("expiring");
  const [sortKey, setSortKey] = React.useState("overall");
  const [sortDir, setSortDir] = React.useState("desc");
  const [selectedId, setSelectedId] = React.useState(null);
  const [panelMode, setPanelMode] = React.useState("detail"); // detail | negotiate
  const [busy, setBusy] = React.useState(false);
  const [error, setError] = React.useState("");
  const [, setResponse] = React.useState(null);
  const [dayFlash, setDayFlash] = React.useState(null);
  const [dealPopup, setDealPopup] = React.useState(null);
  // D8: players re-signed this visit stay in the list with a confirmation row.
  const [resignedMap, setResignedMap] = React.useState({});
  const rowRefs = React.useRef({});
  const tableWrapRef = React.useRef(null);

  const applyOfficeOrResign = React.useCallback((office, resign) => {
    if (resign && (resign.contracts || resign.expiring_contracts)) {
      setPayload((prev) => ({
        ...resign,
        // Prefer live office snapshot when both are present — resign blob alone
        // can lag if office was rebuilt after the signing.
        cap_snapshot:
          office?.cap_snapshot ||
          office?.team_cap ||
          resign.cap_snapshot ||
          prev?.cap_snapshot,
        contract_slots: office?.contract_slots || resign.contract_slots || prev?.contract_slots,
      }));
      return;
    }
    if (!office) return;
    const contracts = safeArray(office.contracts);
    const expiring = safeArray(office.expiring);
    const rfa = safeArray(office.rfa_rights);
    setPayload((prev) => ({
      ...prev,
      version: 3,
      contracts,
      expiring_contracts: expiring,
      rfa_rights: rfa.map((row) => {
        const sheets = safeArray(office.pending_offer_sheets);
        const hit = sheets.find((s) => String(s.player_id) === String(row.player_id));
        return hit
          ? {
              ...row,
              offer_sheet_pending: true,
              pending_offer_sheet: hit,
              offer_sheet_aav_m: hit.aav_m,
              offer_sheet_compensation: hit.compensation_label || hit.compensation_tier,
            }
          : row;
      }),
      pending_offer_sheets: office.pending_offer_sheets || [],
      cap_snapshot: office.cap_snapshot || office.team_cap || prev.cap_snapshot,
      contract_slots: office.contract_slots || prev.contract_slots,
      summary: office.summary || prev.summary,
      grouped: {
        pending_ufa: expiring.filter((r) => String(r.expiry_status || "").toUpperCase() === "UFA"),
        pending_rfa: [
          ...expiring.filter((r) => String(r.expiry_status || "").toUpperCase() === "RFA"),
          ...rfa,
        ],
        ...(prev.grouped || {}),
      },
      pending_decisions: [
        ...expiring,
        ...rfa,
      ],
      can_continue: prev.can_continue !== false,
      warning_reasons: prev.warning_reasons || [],
    }));
  }, []);

  React.useEffect(() => {
    let cancelled = false;
    async function hydrate() {
      const hasRows = safeArray(initial?.contracts).length > 0;
      if (hasRows) {
        setLoading(false);
        return;
      }
      setLoading(true);
      try {
        const office = await getContractOffice();
        if (!cancelled) applyOfficeOrResign(office, null);
      } catch (e) {
        if (!cancelled) setError(String(e?.message || "Contract office unavailable"));
      } finally {
        if (!cancelled) setLoading(false);
      }
    }
    hydrate();
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);


  const contracts = safeArray(payload?.contracts);
  const expiring = safeArray(payload?.expiring_contracts || payload?.expiring);
  const grouped = payload?.grouped || {};
  const ufa = safeArray(grouped.pending_ufa);
  const rfa = safeArray(grouped.pending_rfa);
  const pending = safeArray(
    payload?.pending_decisions?.length
      ? payload.pending_decisions
      : [...ufa, ...rfa, ...expiring]
  );
  const summary = payload?.summary || {};
  const cap = payload?.cap_snapshot || franchiseState?.team?.cap || franchiseState?.salary_cap || {};
  const slots = payload?.contract_slots || {};
  const warnings = safeArray(payload?.warning_reasons);
  const blocking = safeArray(payload?.blocking_decisions || payload?.blocking_reasons);
  const canContinue = payload?.can_continue !== false && !safeArray(payload?.blocking_decisions).length;

  const selected =
    contracts.find((r) => String(r.player_id) === String(selectedId)) ||
    pending.find((r) => String(r.player_id) === String(selectedId)) ||
    null;


  React.useEffect(() => {
    setResponse(null);
    setError("");
  }, [selectedId]);

  const resignSeasonYear = intOr(payload?.season_year, 0);

  const resignRowStatus = (row) => {
    if (!row) return "—";
    if (row.extension_signed) return "Extended";
    const phase = String(row.phase_status || row.negotiation_status || "").toLowerCase();
    if (phase === "accepted") return "Accepted";
    if (phase === "rejected") return "Rejected";
    if (phase === "countered") return "Countered";
    if (phase === "pending") return "Pending";
    if (phase === "released") return "Released";
    if (phase === "lapsed") return "Lapsed";
    if (row.contract_status === "rfa_rights") return "RFA Rights";
    if (!resignIsThisJuly(row, resignSeasonYear) && intOr(row.years_remaining, 0) > 0) {
      const clause = String(row.clause_label || "");
      if (clause && clause !== "None") return clause;
      return "Signed";
    }
    if (resignIsThisJuly(row, resignSeasonYear)) return "Expiring";
    return row.expiry_status || row.contract_status || "—";
  };

  const resignOffer = (row) => {
    const phase = String(row?.phase_status || row?.negotiation_status || "").toLowerCase();
    if (phase === "pending") return row?.pending_offer || row?.phase_last_offer || null;
    if (phase === "accepted") return row?.phase_terms || null;
    return null;
  };

  const resignMoney = (row) => {
    const offer = resignOffer(row);
    const phase = String(row?.phase_status || row?.negotiation_status || "").toLowerCase();
    if (offer && offer.aav_m != null && (phase === "pending" || (phase === "accepted" && resignIsThisJuly(row, resignSeasonYear)))) {
      return offer.aav_m;
    }
    return row?.aav_m ?? row?.cap_hit_m ?? row?.current_cap_hit;
  };

  const resignTermText = (row) => {
    const phase = String(row?.phase_status || row?.negotiation_status || "").toLowerCase();
    const offer = resignOffer(row);
    if (phase === "pending" && offer?.years) return `Offer ${offer.years}y`;
    if (phase === "accepted" && offer?.years && resignIsThisJuly(row, resignSeasonYear)) {
      return [offer.expiry_year, `${offer.years}y`].filter(Boolean).join(" · ");
    }
    return (
      [row?.expiry_year, row?.years_remaining != null ? `${row.years_remaining}y` : null]
        .filter(Boolean)
        .join(" · ") || "—"
    );
  };

  const filterCounts = React.useMemo(() => {
    const rows = contracts;
    const thisJuly = (r) => resignIsThisJuly(r, resignSeasonYear);
    return {
      all: rows.length,
      expiring: rows.filter((r) => !r.extension_signed && thisJuly(r)).length,
      ufa: rows.filter(
        (r) => thisJuly(r) && (String(r.expiry_status || r.expiry_type || "").toUpperCase() === "UFA" || r.own_ufa),
      ).length,
      rfa: rows.filter(
        (r) =>
          r.contract_status === "rfa_rights" ||
          (thisJuly(r) && String(r.expiry_status || r.expiry_type || "").toUpperCase() === "RFA"),
      ).length,
      signed: rows.filter((r) => !thisJuly(r) && intOr(r.years_remaining, 0) > 0 && r.contract_status !== "rfa_rights").length,
      extension: rows.filter((r) => r.extension_eligible === true).length,
      minors: rows.filter((r) => r.in_minors || String(r.role || "").toLowerCase().includes("minor")).length,
      unsigned: rows.filter((r) => r.contract_status === "rfa_rights" || r.qualifying_offer_eligible).length,
    };
  }, [contracts, resignSeasonYear]);

  const visibleRows = React.useMemo(() => {
    let rows = [...contracts];
    const phaseStatus = (r) => String(r.phase_status || r.negotiation_status || "").toLowerCase();
    const isPhaseAccepted = (r) => phaseStatus(r) === "accepted";
    const isPhaseReleased = (r) => phaseStatus(r) === "released" || phaseStatus(r) === "lapsed";
    const isPhaseRejected = (r) => phaseStatus(r) === "rejected";
    const wasExpiring = (r) => {
      if (isPhaseAccepted(r) || r.pending_extension || r.extension_signed) return false;
      if (isPhaseReleased(r) || isPhaseRejected(r)) return true;
      return resignIsThisJuly(r, resignSeasonYear);
    };

    if (filter === "expiring") {
      rows = rows.filter((r) => wasExpiring(r) || resignedMap[String(r.player_id || "")]);
    } else if (filter === "ufa") {
      rows = rows.filter(
        (r) =>
          r.own_ufa === true ||
          (resignIsThisJuly(r, resignSeasonYear) &&
            String(r.expiry_status || r.expiry_type || "").toUpperCase() === "UFA") ||
          (isPhaseRejected(r) && String(r.expiry_status || "").toUpperCase() === "UFA")
      );
    } else if (filter === "rfa") {
      rows = rows.filter(
        (r) =>
          r.contract_status === "rfa_rights" ||
          (resignIsThisJuly(r, resignSeasonYear) &&
            String(r.expiry_status || r.expiry_type || "").toUpperCase() === "RFA") ||
          (isPhaseReleased(r) && String(r.expiry_status || r.expiry_type || "").toUpperCase() === "RFA")
      );
    } else if (filter === "signed") {
      rows = rows.filter(
        (r) =>
          isPhaseAccepted(r) ||
          (!resignIsThisJuly(r, resignSeasonYear) &&
            intOr(r.years_remaining, 0) > 0 &&
            r.contract_status !== "rfa_rights" &&
            r.contract_status !== "released")
      );
    } else if (filter === "extension") {
      // Current free-agency / re-sign class only — not players still owed another season.
      rows = rows.filter((r) => r.extension_eligible === true);
    } else if (filter === "minors") {
      rows = rows.filter((r) => r.in_minors || String(r.tags || []).includes("Minor"));
    } else if (filter === "unsigned") {
      rows = rows.filter((r) => r.contract_status === "rfa_rights" || r.qualifying_offer_eligible);
    }

    const dir = sortDir === "asc" ? 1 : -1;
    const groupRank = (r) => RESIGN_GROUPS.findIndex(([k]) => k === resignGroup(r));
    rows.sort((a, b) => {
      // Decisions first: who needs a reply, then who you're waiting on, then the rest.
      if (filter !== "all") {
        const ga = groupRank(a);
        const gb = groupRank(b);
        if (ga !== gb) return ga - gb;
      }
      const av = sortValue(a, sortKey);
      const bv = sortValue(b, sortKey);
      if (av < bv) return -1 * dir;
      if (av > bv) return 1 * dir;
      return String(a.name || "").localeCompare(String(b.name || ""));
    });
    return rows;
  }, [contracts, filter, sortKey, sortDir, resignSeasonYear, resignedMap]);

  // Open the desk on the first player who needs something; after that the GM's pick stands.
  const autoPickedRef = React.useRef(false);
  React.useEffect(() => {
    if (autoPickedRef.current || selectedId || !visibleRows.length) return;
    const first = visibleRows.find((r) => resignGroup(r) === "reply")
      || visibleRows.find((r) => resignGroup(r) === "waiting")
      || visibleRows.find((r) => resignGroup(r) === "open");
    if (first) {
      autoPickedRef.current = true;
      setSelectedId(String(first.player_id || ""));
    }
  }, [visibleRows, selectedId]);

  const selectPlayer = (id, { openNegotiate = false } = {}) => {
    setSelectedId(String(id));
    setPanelMode(openNegotiate ? "negotiate" : "detail");
    setResponse(null);
    setError("");
    requestAnimationFrame(() => {
      const node = rowRefs.current[String(id)];
      if (node?.scrollIntoView) node.scrollIntoView({ block: "nearest", behavior: "smooth" });
    });
  };

  const toggleSort = (key) => {
    if (sortKey === key) setSortDir((d) => (d === "asc" ? "desc" : "asc"));
    else {
      setSortKey(key);
      setSortDir(key === "name" ? "asc" : "desc");
    }
  };

  const capSpace = Number(
    cap.usable_cap_space_m ?? cap.cap_space ?? franchiseState?.team?.cap_space ?? 0
  );
  const resignBonusRules = payload?.signing_bonus || {};
  const askAav = Number(
    selected?.player_ask_aav_m ??
      selected?.requested_cap_hit ??
      selected?.qualifying_offer_aav_m ??
      selected?.previous_aav_m ??
      0
  );
  const askYears = Number(selected?.requested_term ?? selected?.extension_estimate?.likelyTerm ?? 0);

  const runAction = async (actionFn, { announceDeal = false } = {}) => {
    if (busy) return;
    setBusy(true);
    setError("");
    try {
      const result = await actionFn();
      if (result?.re_sign || result?.contracts?.contracts) {
        applyOfficeOrResign(result.office, result.re_sign || result.contracts);
      } else if (result?.office) {
        applyOfficeOrResign(result.office, null);
      }
      if (result?.status === "accepted" || result?.ok) {
        setResponse(result);
        if (announceDeal) {
          const popup = buildDealOutcome(result, {
            playerName: getPlayerName(selected),
            contextLabel: "Player re-sign",
          });
          if (popup) setDealPopup(popup);
        }
        if (result?.status === "pending") {
          setPanelMode("negotiate");
        } else if (result?.ok && result?.status !== "evaluated" && result?.status !== "pending") {
          // Keep the resolved player selected so Accepted / Released stays on the desk.
          setPanelMode("detail");
          if (selected?.player_id) setSelectedId(String(selected.player_id));
        }
      } else if (result?.status === "countered" || result?.status === "rejected") {
        setResponse(result);
        if (announceDeal) {
          const popup = buildDealOutcome(result, {
            playerName: getPlayerName(selected),
            contextLabel: "Player re-sign",
          });
          if (popup) setDealPopup(popup);
        }
        setPanelMode("negotiate");
        if (selected?.player_id) setSelectedId(String(selected.player_id));
      } else if (!result?.ok) {
        setError(result?.reason || "Action failed");
        setResponse(result);
        if (announceDeal && (result?.status === "rejected" || result?.reason)) {
          const popup = buildDealOutcome(
            { ...result, status: result.status || "rejected" },
            {
              playerName: getPlayerName(selected),
              contextLabel: "Player re-sign",
            }
          );
          if (popup) setDealPopup(popup);
        }
      }
      return result;
    } catch (e) {
      setError(String(e?.message || "Action failed"));
      return null;
    } finally {
      setBusy(false);
    }
  };

  const simNegotiationDay = async () => {
    if (busy) return;
    setBusy(true);
    setError("");
    try {
      const result = await advanceContractNegotiationDay(1);
      if (result?.re_sign || result?.contracts) {
        applyOfficeOrResign(null, result.re_sign || result.contracts);
      }
      const signed = safeArray(result?.signed);
      const fresh = result?.re_sign || result?.contracts || {};
      const freshRows = safeArray(fresh.contracts).concat(safeArray(fresh.expiring_contracts));
      const countered = freshRows.filter((r) => resignPhase(r) === "countered").map((r) => r.name).filter(Boolean);
      const turnedDown = safeArray(result?.rejected).filter((x) => x?.reason === "declined_after_thinking");
      const lapsed = safeArray(result?.rejected).length - turnedDown.length;
      const waiting = safeArray(result?.still_pending).length;
      const parts = [];
      if (signed.length) parts.push(`${signed.map((x) => x.name || x.player_id).join(", ")} signed`);
      if (countered.length) parts.push(`${[...new Set(countered)].slice(0, 3).join(", ")} ${countered.length === 1 ? "returned a counteroffer" : "returned counteroffers"}`);
      if (turnedDown.length) {
        parts.push(`${turnedDown.map((x) => x.name || x.player_id).slice(0, 3).join(", ")} slept on it and said no`);
      }
      if (lapsed) parts.push(`${lapsed} offer${lapsed === 1 ? "" : "s"} lapsed`);
      if (!parts.length) parts.push(waiting ? `${waiting} offer${waiting === 1 ? " is" : "s are"} still being considered` : "A quiet day: nobody answered");
      setDayFlash(`Day ${result?.own_fa_window?.day ?? "—"}: ${parts.join(" · ")}.`);
      setResponse(result);
    } catch (e) {
      setError(String(e?.message || "Could not advance day"));
    } finally {
      setBusy(false);
    }
  };

  const selectedOvr = selected?.overall ?? selected?.ovr ?? getPlayerOverall(selected);
  const selectedInterest = resignInterestLabel(selected);
  const selectedArchetype = resignArchetype(selected);
  const agentBits = resignAgentBits(selected, askAav, askYears);
  // Header and filter chips count the same rows (they used to disagree: 30/19/11 vs 31/20/11).
  const decisionCount = filterCounts.expiring;
  const ufaCount = filterCounts.ufa;
  const rfaCount = filterCounts.rfa;
  const groupCounts = RESIGN_GROUPS.reduce((acc, [k]) => ({ ...acc, [k]: visibleRows.filter((r) => resignGroup(r) === k).length }), {});
  const ownWindow = payload?.own_fa_window || {};
  const windowDay = Number(ownWindow.day || 0);
  const windowTotal = Number(ownWindow.days_total || 7);
  const windowOpen = Boolean(ownWindow.complete) || windowDay >= windowTotal;
  const continueDisabled = busy || !canContinue || !windowOpen;
  const continueTitle = continueDisabled
    ? (!windowOpen
        ? `Sim all ${windowTotal} re-sign days before opening free agency (${windowDay}/${windowTotal})`
        : safeArray(payload?.blocking_reasons)[0] ||
          (blocking[0]?.message || blocking[0]) ||
          "Resolve required RFA decisions before continuing")
    : undefined;
  const slotUsed =
    slots.used != null
      ? slots.used
      : slots.limit != null && slots.open != null
        ? slots.limit - slots.open
        : null;

  return (
    <>
    <DealOutcomeModal prefix={prefix} deal={dealPopup} onClose={() => setDealPopup(null)} />
    <CinematicEventShell
      prefix={prefix}
      phaseLabel="RE-SIGNING DESK"
      phaseStyle="text"
      titleVariant="ledger"
      rootClassName={`${prefix}-root--ledger`}
      seasonLabel={seasonLabel(franchiseState)}
      title="Negotiation Desk"
      hideTitle
      hideEyebrow
      ctaLabel="Open Free Agency"
      hideTicker
      persistRevealKey="resign-revealed"
      footerAlign="split"
      onContinue={continueDisabled ? undefined : onContinue}
      onBack={onBack}
      hideRail
      railTitle="Queue"
      railHint={null}
      heroContent={
        <div className={`${prefix}-workspace`}>
          <div className={`${prefix}-head`}>
            <div className={`${prefix}-head__title`}>
              <h1 className={`${prefix}-page-title is-compact`}>Re-signing desk</h1>
              <p>
                {groupCounts.reply ? <b className="is-reply">{groupCounts.reply} need{groupCounts.reply === 1 ? "s" : ""} your reply · </b> : null}
                <b>{decisionCount}</b> {decisionCount === 1 ? "decision" : "decisions"} · {ufaCount} UFA · {rfaCount} RFA
              </p>
            </div>
            <div className={`${prefix}-head__cap`}>
              <strong>{formatMoney(capSpace)}</strong>
              <span>
                cap space{slotUsed != null && slots.limit != null ? ` · ${slotUsed}/${slots.limit} contracts` : ""}
                {resignSeasonYear ? ` · ${resignSeasonYear}–${String(Number(resignSeasonYear) + 1).slice(-2)} books` : ""}
              </span>
            </div>
            <div className={`${prefix}-head__window`}>
              <span className={`${prefix}-head__day`}>
                <b>Day {windowDay} of {windowTotal}</b>
                <small>{windowOpen ? "Free agency can open" : `Free agency opens after Day ${windowTotal}`}</small>
              </span>
              <button
                type="button"
                className={`${prefix}-sim-day-btn`}
                disabled={busy || Boolean(ownWindow.complete)}
                onClick={simNegotiationDay}
              >
                {ownWindow.complete ? "Window closed" : `Advance to Day ${windowDay + 1}`}
              </button>
            </div>
          </div>
          {dayFlash || warnings[0] ? (
            <p className={`${prefix}-head__flash`} role="status">{dayFlash || warnings[0]}</p>
          ) : null}
          <div className={`${prefix}-filter-row`} role="tablist" aria-label="Filter players">
            {[
              ["expiring", "Decisions"],
              ["ufa", "UFAs"],
              ["rfa", "RFAs"],
              ["extension", "Extension-eligible"],
              ["all", "Whole roster"],
            ].map(([id, label]) => (
              <button
                key={id}
                type="button"
                role="tab"
                aria-selected={filter === id}
                className={`${prefix}-filter-chip${filter === id ? " is-active" : ""}`}
                onClick={() => setFilter(id)}
              >
                {label}
                <em>{filterCounts[id] ?? ""}</em>
              </button>
            ))}
          </div>

          <div className={`${prefix}-table-layout`}>
            <div className={`${prefix}-table-wrap`} ref={tableWrapRef}>
              {loading ? (
                <p className={`${prefix}-empty`}>Loading organization contracts…</p>
              ) : visibleRows.length === 0 ? (
                <p className={`${prefix}-empty`}>No players match this filter.</p>
              ) : (
                <table className={`${prefix}-table`}>
                  <thead>
                    <tr>
                      <th onClick={() => toggleSort("name")}>Player</th>
                      <th>Pos</th>
                      <th onClick={() => toggleSort("age")}>Age</th>
                      <th onClick={() => toggleSort("overall")}>OVR</th>
                      <th onClick={() => toggleSort("status")}>Status</th>
                      <th onClick={() => toggleSort("cap")}>Cap hit</th>
                      <th onClick={() => toggleSort("expiry")}>Contract</th>
                      <th onClick={() => toggleSort("interest")}>Interest</th>
                      <th>Next step</th>
                    </tr>
                  </thead>
                  <tbody>
                    {visibleRows.map((row, rowIdx) => {
                      const id = String(row.player_id || "");
                      const grp = resignGroup(row);
                      const prevGrp = rowIdx > 0 ? resignGroup(visibleRows[rowIdx - 1]) : null;
                      const groupHeader = filter !== "all" && grp !== prevGrp
                        ? RESIGN_GROUPS.find(([k]) => k === grp)
                        : null;
                      const next = resignNextStep(row);
                      const active = id === String(selectedId);
                      const headshotPlayer = ensurePlayerHeadshotFields({
                        ...row,
                        id,
                        player_id: id,
                      });
                      const phase = String(row.phase_status || row.negotiation_status || "").toLowerCase();
                      const status = resignRowStatus(row);
                      const statusTone =
                        phase === "accepted"
                          ? "accepted"
                          : phase === "rejected"
                            ? "rejected"
                            : phase === "released"
                              ? "released"
                              : phase === "lapsed"
                                ? "lapsed"
                                : phase === "countered"
                                  ? "countered"
                                  : phase === "pending"
                                    ? "pending"
                                    : "";
                      const terminal = Boolean(row.phase_terminal) || ["accepted", "released", "lapsed"].includes(phase);
                      const primaryAction = terminal
                        ? null
                        : safeArray(row.available_actions).find((a) =>
                            ["negotiate_extension", "qualify_rfa"].includes(a.id)
                          );
                      const ovr = row.overall ?? row.ovr ?? getPlayerOverall(row);
                      const interest = resignInterestLabel(row);
                      const resignedInfo = resignedMap[id]
                        ? {
                            aav: resignedMap[id].aav ?? row.phase_terms?.aav_m ?? row.pending_extension?.aav_m ?? null,
                            years: resignedMap[id].years ?? row.phase_terms?.years ?? row.pending_extension?.years ?? null,
                          }
                        : null;
                      return (
                        <React.Fragment key={id}>
                        {groupHeader ? (
                          <tr className={`resign-group-row is-${grp}`}>
                            <td colSpan={9}>
                              <span>{groupHeader[1]}</span>
                              <em>{groupCounts[grp] || 0}</em>
                            </td>
                          </tr>
                        ) : null}
                        <tr
                          key={id}
                          ref={(node) => {
                            if (id) rowRefs.current[id] = node;
                          }}
                          className={[
                            active ? "is-selected" : "",
                            primaryAction ? "is-actionable" : "is-settled",
                            `is-grp-${grp}`,
                          ]
                            .filter(Boolean)
                            .join(" ")}
                          onClick={() => selectPlayer(id)}
                        >
                          <td>
                            <div className={`${prefix}-player-cell`}>
                              <span className={`${prefix}-shot-frame`}>
                                <PlayerHeadshot player={headshotPlayer} size="sm" />
                              </span>
                              <strong>
                                {row.name || getPlayerName(row)}
                                {row.roster_level && row.roster_level !== "NHL" ? ` · ${row.roster_level}` : ""}
                              </strong>
                            </div>
                          </td>
                          <td>{row.position || getPlayerPosition(row)}</td>
                          <td>{row.age ?? "—"}</td>
                          <td>
                            <span className={`${prefix}-ovr tone-${resignOvrTone(ovr)}`}>
                              {ovr ?? "—"}
                            </span>
                          </td>
                          <td>
                            <span className={`${prefix}-status-chip${statusTone ? ` tone-${statusTone}` : ""}`}>
                              {status}
                            </span>
                          </td>
                          <td>{resignMoneyOrDash(resignMoney(row))}</td>
                          <td className="resign-when-cell">{resignWhen(row, resignSeasonYear)}</td>
                          <td>
                            {primaryAction || statusTone ? (
                              <span className={`${prefix}-interest-pill tone-${resignInterestTone(interest)}`}>
                                {interest}
                              </span>
                            ) : null}
                          </td>
                          <td>
                            {next ? (
                              <span className={`resign-next is-${next.key}`}>{next.label}</span>
                            ) : (
                              <span className="resign-next is-none">{statusTone ? status : "—"}</span>
                            )}
                          </td>
                        </tr>
                        {resignedInfo ? (
                          <tr className="resign-confirm-row" onClick={() => selectPlayer(id)}>
                            <td colSpan={9}>
                              <span className="resign-confirm-chip">
                                <b>✓ Re-signed</b>
                                {resignedInfo.years ? <span> · {resignedInfo.years} year{Number(resignedInfo.years) === 1 ? "" : "s"}</span> : null}
                                {resignedInfo.aav != null ? <span> · {formatMoney(resignedInfo.aav)} AAV</span> : null}
                                <span> · Player accepted</span>
                              </span>
                            </td>
                          </tr>
                        ) : null}
                        </React.Fragment>
                      );
                    })}
                  </tbody>
                </table>
              )}
            </div>

            <aside className={`${prefix}-detail-panel is-focal`}>
              {!selected ? (
                <p className={`${prefix}-empty`}>Select a player to open the desk.</p>
              ) : (
                <>
                  <div className={`${prefix}-identity`}>
                    <div className={`${prefix}-identity-shot`}>
                      <PlayerHeadshot
                        player={ensurePlayerHeadshotFields({
                          ...selected,
                          id: selected.player_id,
                          player_id: selected.player_id,
                          name: selected.name,
                          position: selected.position,
                          age: selected.age,
                        })}
                        size="lg"
                      />
                    </div>
                    <div className={`${prefix}-identity-copy`}>
                      <span className={`${prefix}-ovr-badge tone-${resignOvrTone(selectedOvr)}`}>
                        {selectedOvr ?? "—"} <em>OVR</em>
                      </span>
                      <h3>
                        {String(selected.name || getPlayerName(selected) || "")}
                        {selected.roster_level && selected.roster_level !== "NHL" ? ` · ${selected.roster_level}` : ""}
                      </h3>
                      <p>
                        {[
                          selected.position || getPlayerPosition(selected),
                          selected.age != null ? `Age ${selected.age}` : null,
                          selectedArchetype,
                        ]
                          .filter(Boolean)
                          .join(" · ")}
                      </p>
                    </div>
                  </div>

                  <div className={`${prefix}-detail-tabs`}>
                    <button
                      type="button"
                      className={panelMode === "detail" ? "is-active" : ""}
                      onClick={() => setPanelMode("detail")}
                    >
                      Contract
                    </button>
                    <button
                      type="button"
                      className={panelMode === "negotiate" ? "is-active" : ""}
                      onClick={() => setPanelMode("negotiate")}
                      disabled={
                        !safeArray(selected.available_actions).some((a) =>
                          ["negotiate_extension", "qualify_rfa"].includes(a.id)
                        )
                      }
                    >
                      Negotiate
                    </button>
                  </div>

                  {(
                    <div className={`${prefix}-detail-body`}>
                      {(() => {
                        const next = resignNextStep(selected);
                        const current = Number(selected.aav_m ?? selected.previous_aav_m ?? selected.current_cap_hit ?? 0);
                        const raise = askAav > 0 && current > 0 ? askAav - current : null;
                        const comp = selected.extension_estimate || {};
                        const mine = selected.phase_last_offer || null;
                        const his = resignPhase(selected) === "countered" ? selected.phase_terms || null : null;
                        const onPrimary = () => {
                          if (!next) return;
                          if (next.key === "qualify") runAction(() => qualifyRfa({ player_id: selected.player_id }));
                          else if (next.key === "sheet") runAction(() => matchOfferSheet({ player_id: selected.player_id }));
                          else if (next.key === "arb") runAction(() => settleArbitration({ player_id: selected.player_id }));
                          else setPanelMode("negotiate");
                        };
                        return (
                          <section className={`resign-ask is-${resignGroup(selected)}`}>
                            {his ? (
                              <div className="resign-ask__compare">
                                <div>
                                  <span>Your offer</span>
                                  <b>{mine ? `${resignMoneyOrDash(mine.aav_m)} × ${mine.years || "—"}` : "—"}</b>
                                </div>
                                <i aria-hidden="true">→</i>
                                <div className="is-counter">
                                  <span>His counter</span>
                                  <b>
                                    <em className={mine && Number(his.aav_m) !== Number(mine.aav_m) ? "is-changed" : ""}>{resignMoneyOrDash(his.aav_m)}</em>
                                    {" × "}
                                    <em className={mine && Number(his.years) !== Number(mine.years) ? "is-changed" : ""}>{his.years || "—"}</em>
                                  </b>
                                </div>
                              </div>
                            ) : (
                              <div className="resign-ask__main">
                                <span>{selected.contract_status === "rfa_rights" || selected.can_qualify ? "Asking (qualifying offer floor)" : "Asking price"}</span>
                                <b>{askAav > 0 ? `${formatMoney(askAav)} × ${askYears || (selected.can_qualify ? 1 : "—")} yr${Number(askYears) === 1 ? "" : "s"}` : "—"}</b>
                              </div>
                            )}
                            <dl className="resign-ask__facts">
                              <div><dt>Current cap hit</dt><dd>{resignMoneyOrDash(current)}</dd></div>
                              <div>
                                <dt>Requested raise</dt>
                                <dd className={raise != null ? (raise > 0 ? "is-up" : "is-down") : ""}>
                                  {raise == null ? "—" : `${raise >= 0 ? "+" : "−"}${formatMoney(Math.abs(raise))} / season`}
                                </dd>
                              </div>
                              <div>
                                <dt>Market comparison</dt>
                                <dd>{comp.likelyAav != null ? `${formatMoney(comp.likelyAav)} × ${comp.likelyTerm || "—"} yrs` : "—"}</dd>
                              </div>
                              <div>
                                <dt>Interest</dt>
                                <dd><span className={`${prefix}-interest-pill tone-${resignInterestTone(selectedInterest)}`}>{selectedInterest}</span></dd>
                              </div>
                              <div className="is-wide"><dt>Timing</dt><dd>{resignWhen(selected, resignSeasonYear)}</dd></div>
                            </dl>
                            {askYears && comp.likelyTerm && Number(askYears) !== Number(comp.likelyTerm) ? (
                              <p className="resign-ask__note">
                                He's asking for {askYears} year{Number(askYears) === 1 ? "" : "s"}; the market would give a player like him about {comp.likelyTerm}.
                                {Number(askYears) < Number(comp.likelyTerm) ? " Short and pricier, or longer and cheaper?" : " Long term carries the risk."}
                              </p>
                            ) : null}
                            {next ? (
                              <button type="button" className="resign-ask__primary" disabled={busy} onClick={onPrimary}>
                                {next.key === "qualify" && selected.qualifying_offer_aav_m != null
                                  ? `Qualify RFA · ${formatMoney(selected.qualifying_offer_aav_m)}`
                                  : next.label}
                              </button>
                            ) : (
                              <p className="resign-ask__note">{selected.phase_reason || resignRowStatus(selected)}</p>
                            )}
                          </section>
                        );
                      })()}
                      <div className={`${prefix}-dossier-grid`}>
                        <div>
                          <span>Cap hit</span>
                          <strong>
                            {formatMoney(
                              selected.aav_m ??
                                selected.previous_aav_m ??
                                selected.qualifying_offer_aav_m ??
                                selected.current_cap_hit
                            )}
                          </strong>
                        </div>
                        <div>
                          <span>Term left</span>
                          <strong>
                            {selected.contract_status === "rfa_rights"
                              ? "Rights"
                              : selected.years_remaining ?? "—"}
                          </strong>
                        </div>
                        <div>
                          <span>Expiry</span>
                          <strong>
                            {[selected.expiry_year, selected.expiry_status || selected.expiry_type]
                              .filter(Boolean)
                              .join(" · ") || "—"}
                          </strong>
                        </div>
                        <div>
                          <span>Interest</span>
                          <strong>
                            <span
                              className={`${prefix}-interest-pill tone-${resignInterestTone(selectedInterest)}`}
                            >
                              {selectedInterest}
                            </span>
                          </strong>
                        </div>

                        <div>
                          <span>Clauses</span>
                          <strong>{selected.clause_label || selected.clauseLabel || "None"}</strong>
                        </div>
                      </div>
                      {selected.extension_estimate?.likelyAav != null ? (
                        <p className={`${prefix}-context`}>
                          Market comp {formatMoney(selected.extension_estimate.likelyAav)} ×{" "}
                          {selected.extension_estimate.likelyTerm || "—"}y
                          {selected.extension_estimate.risk
                            ? ` · ${selected.extension_estimate.risk}`
                            : ""}
                        </p>
                      ) : null}
                      {agentBits[0] ? <p className={`${prefix}-context`}>{agentBits[0]}</p> : null}
                      {safeArray(selected.available_actions).some((a) => !["view_dossier", "negotiate_extension", "qualify_rfa"].includes(a.id)) ? (
                      <details className="resign-roster-actions">
                        <summary>Roster actions</summary>
                      <div className={`${prefix}-decision-list`}>
                        {safeArray(selected.available_actions)
                          .filter((a) => !["view_dossier", "negotiate_extension", "qualify_rfa"].includes(a.id))
                          .map((a) => (
                            <button
                              key={a.id}
                              type="button"
                              className={`${prefix}-decision-btn${
                                a.id === "negotiate_extension" || a.id === "qualify_rfa"
                                  ? " is-recommended"
                                  : ""
                              }`}
                              disabled={busy || a.enabled === false}
                              onClick={() => {
                                if (a.id === "negotiate_extension") setPanelMode("negotiate");
                                else if (a.id === "qualify_rfa") {
                                  runAction(() => qualifyRfa({ player_id: selected.player_id }));
                                } else if (a.id === "walk_away") {
                                  runAction(() => releaseRfaRights({ player_id: selected.player_id }));
                                }
                              }}
                            >
                              <span>{a.label}</span>
                            </button>
                          ))}
                      </div>
                      </details>
                      ) : null}
                        {(selected.can_qualify ||
                          selected.arbitration_eligible ||
                          selected.can_file_arbitration ||
                          selected.arbitration_filed ||
                          selected.offer_sheet_pending ||
                          selected.pending_offer_sheet) && (
                          <div className={`${prefix}-special-actions`}>
                            {false && selected.can_qualify ? (
                              <button
                                type="button"
                                className={`${prefix}-decision-btn is-recommended`}
                                disabled={busy}
                                onClick={() =>
                                  runAction(() => qualifyRfa({ player_id: selected.player_id }))
                                }
                              >
                                <span>
                                  Qualifying offer
                                  <span className={`${prefix}-decision-meta`}>
                                    {selected.qualifying_offer_aav_m != null
                                      ? formatMoney(selected.qualifying_offer_aav_m)
                                      : "QO"}
                                  </span>
                                </span>
                              </button>
                            ) : null}
                            {selected.arbitration_eligible || selected.can_file_arbitration ? (
                              <button
                                type="button"
                                className={`${prefix}-decision-btn`}
                                disabled={busy}
                                onClick={() =>
                                  runAction(() =>
                                    fileArbitration({
                                      player_id: selected.player_id,
                                      player_ask_m:
                                        Number(
                                          selected.player_ask_aav_m ||
                                            selected.requested_cap_hit ||
                                            selected.qualifying_offer_aav_m
                                        ) || 0,
                                    })
                                  )
                                }
                              >
                                <span>File arbitration</span>
                              </button>
                            ) : null}
                            {false && selected.arbitration_filed ? (
                              <button
                                type="button"
                                className={`${prefix}-decision-btn is-recommended`}
                                disabled={busy}
                                onClick={() =>
                                  runAction(() =>
                                    settleArbitration({ player_id: selected.player_id })
                                  )
                                }
                              >
                                <span>Settle arbitration</span>
                              </button>
                            ) : null}
                            {selected.offer_sheet_pending || selected.pending_offer_sheet ? (
                              <>

                                <button
                                  type="button"
                                  className={`${prefix}-decision-btn`}
                                  disabled={busy}
                                  onClick={() =>
                                    runAction(() =>
                                      declineOfferSheet({ player_id: selected.player_id })
                                    )
                                  }
                                >
                                  <span>Decline sheet</span>
                                </button>
                              </>
                            ) : null}
                          </div>
                        )}
                      {selected.ineligible_reason ? (
                        <p className={`${prefix}-context`}>{selected.ineligible_reason}</p>
                      ) : null}
                      {error ? <p className={`${prefix}-warn`} role="alert">{error}</p> : null}
                    </div>
                  )}
                  {panelMode === "negotiate" ? (
                    <NegotiationRoom
                      kicker={`Re-sign · ${seasonLabel(franchiseState)}`}
                      title={`Contract talks · ${String(selected.name || getPlayerName(selected) || "Player")}`}
                      onClose={() => !busy && setPanelMode("detail")}
                    >
                    <CapContractNegotiation
                      row={selected}
                      capSnapshot={cap}
                      nextYearProjection={payload?.nextYearProjection || payload?.next_year_projection || {}}
                      signingBonusElig={resignBonusRules}
                      seasonLabel={seasonLabel(franchiseState)}
                      contractTypes={safeArray(selected.legal_contract_types)}
                      backLabel="Back to contract details"
                      busy={busy}
                      onBusy={(v) => setBusy(Boolean(v))}
                      onBack={() => setPanelMode("detail")}
                      onResult={(result, meta) => {
                        if (!result || meta?.preview) return;
                        if (result.re_sign || result.contracts?.contracts) {
                          applyOfficeOrResign(result.office, result.re_sign || result.contracts);
                        } else if (result.office) {
                          applyOfficeOrResign(result.office, null);
                        }
                        setResponse(result);
                        const st = String(result.status || result.player_response?.status || "").toLowerCase();
                        const signedNow = Boolean(result.ok && (st === "accepted" || meta?.signed));
                        // A signing is confirmed inside the negotiation room ("Deal signed!"), which
                        // closes through its own Continue button. Popups here would sit under the room.
                        if (!signedNow && ["countered", "rejected"].includes(st)) {
                          const popup = buildDealOutcome(
                            { ...result, status: st },
                            { playerName: getPlayerName(selected), contextLabel: "Player re-sign" }
                          );
                          if (popup) setDealPopup(popup);
                        }
                        if (signedNow) {
                          if (selected?.player_id) {
                            const sid = String(selected.player_id);
                            const aav = result?.aav_m ?? result?.contract?.aav_m ?? result?.signed_aav_m ?? result?.terms?.aav_m ?? result?.phase_terms?.aav_m;
                            const yrs = result?.years ?? result?.contract?.years ?? result?.signed_years ?? result?.terms?.years ?? result?.phase_terms?.years;
                            setResignedMap((prev) => ({ ...prev, [sid]: { aav: aav ?? null, years: yrs ?? null } }));
                            setSelectedId(sid);
                          }
                        }
                      }}
                    />
                    </NegotiationRoom>
                  ) : null}
                </>
              )}
            </aside>
          </div>
          {continueDisabled ? (
            <p className={`${prefix}-context ${prefix}-continue-note`} title={continueTitle}>
              {continueTitle || "Resolve required decisions before Free Agency."}
            </p>
          ) : null}
        </div>
      }
      railContent={
        pending.length ? (
          pending.slice(0, 24).map((p, i) => {
            const id = String(p.player_id || i);
            const active = id === String(selectedId);
            const ovr = p.overall ?? p.ovr ?? getPlayerOverall(p);
            const interest = resignInterestLabel(p);
            const status = resignRowStatus(p);
            return (
              <button
                key={id}
                type="button"
                className={`${prefix}-rail-btn`}
                onClick={() => selectPlayer(id, { openNegotiate: true })}
              >
                <article className={`${prefix}-queue-card${active ? " is-active" : ""}`}>
                  <PlayerHeadshot player={ensurePlayerHeadshotFields({ ...p, id, player_id: id })} size="xs" />
                  <span className={`${prefix}-ovr tone-${resignOvrTone(ovr)}`}>{ovr ?? "—"}</span>
                  <div className={`${prefix}-queue-body`}>
                    <strong>{p.name || getPlayerName(p)}</strong>
                    <span className={`${prefix}-queue-status`}>
                      {status} · {interest}
                    </span>
                    <em>{formatMoney(p.aav_m ?? p.player_ask_aav_m ?? p.current_cap_hit)}</em>
                  </div>
                </article>
              </button>
            );
          })
        ) : (
          <p className={`${prefix}-empty`}>No pending decisions</p>
        )
      }
    />
    </>
  );
}


/** This July's free-agent class. A year that still covers next season is a signed deal. */
function resignIsThisJuly(row, seasonYear) {
  if (!row) return false;
  if (row.extension_signed || row.pending_extension) return false;
  const phase = String(row.phase_status || row.negotiation_status || "").toLowerCase();
  if (phase === "accepted") return false;
  if (row.own_ufa === true || row.contract_status === "own_ufa") return true;
  if (row.contract_status === "rfa_rights") return true;
  const yrs = intOr(row.years_remaining, 0);
  const expiry = intOr(row.expiry_year, 0);
  const july = Boolean(row.pending_july1_expiry);
  const faYear = intOr(seasonYear, 0) + 1;
  if (yrs > 1 && !july) return false;
  if (expiry > faYear && !july) return false;
  if (july && yrs <= 1) return true;
  return yrs <= 1 && (expiry <= 0 || expiry <= faYear);
}

function intOr(value, fallback) {
  const n = Number(value);
  return Number.isFinite(n) ? n : fallback;
}

function resignOvrTone(ovr) {
  const n = Number(ovr);
  if (n >= 90) return "gold";
  if (n >= 82) return "blue";
  return "grey";
}

function resignInterestTone(label) {
  const s = String(label || "").toLowerCase();
  if (s.includes("high")) return "high";
  if (s.includes("low")) return "low";
  return "med";
}

function resignInterestLabel(row) {
  if (!row) return "Medium";
  if (row.interest_label || row.interest_level) {
    return String(row.interest_label || row.interest_level);
  }
  if (row.stay_interest != null) {
    const n = Number(row.stay_interest);
    if (n >= 70) return "High";
    if (n < 45) return "Low";
    return "Medium";
  }
  const importance = Number(row.team_importance_score);
  if (Number.isFinite(importance)) {
    if (importance >= 0.7) return "High";
    if (importance >= 0.4) return "Medium";
    return "Low";
  }
  const ovr = Number(row.overall ?? row.ovr ?? 0);
  if (ovr >= 88) return "High";
  if (ovr >= 78) return "Medium";
  return "Low";
}

function resignArchetype(row) {
  if (!row) return "Roster Player";
  const tags = safeArray(row.tags).map(String);
  const preferred = tags.find(
    (t) => !/casualty|trade|clause|bargain|bad|fair|overpaid|ntc|nmc/i.test(t)
  );
  if (preferred) return humanizeLabel(preferred) || preferred;
  if (row.player_type || row.archetype) {
    return humanizeLabel(row.player_type || row.archetype);
  }
  const ovr = Number(row.overall ?? row.ovr ?? 0);
  const pos = String(row.position || "").toUpperCase();
  if (ovr >= 92) return pos === "G" ? "Franchise Goalie" : "Elite Playmaker";
  if (ovr >= 88) return "Core Piece";
  if (ovr >= 82) return pos === "D" ? "Top-Pair Defender" : "Top-Six Forward";
  if (ovr >= 76) return "Depth Contributor";
  return "Organizational Depth";
}


function resignAgentBits(row, askAav, askYears) {
  if (!row) return [];
  const lines = [];
  if (askAav) {
    lines.push(`Target AAV ${formatMoney(askAav)}${askYears ? ` over ${askYears} years` : ""}`);
  }
  const ext = row.extension_estimate || {};
  if (ext.likelyAav != null) {
    lines.push(
      `Comparable market ${formatMoney(ext.likelyAav)} × ${ext.likelyTerm || "—"}y (${ext.risk || "risk n/a"})`
    );
  }
  if (row.clause_label && row.clause_label !== "None") {
    lines.push(`Clause preference in play: ${row.clause_label}`);
  }
  const interest = resignInterestLabel(row);
  lines.push(`${interest} interest in staying with the club`);
  return lines.slice(0, 4);
}

function sortValue(row, key) {
  if (key === "name") return String(row.name || "").toLowerCase();
  if (key === "age") return intOr(row.age, 0);
  if (key === "overall") return intOr(row.overall ?? row.ovr, 0);
  if (key === "cap") return Number(row.aav_m ?? row.cap_hit_m ?? 0);
  if (key === "years") return intOr(row.years_remaining, 0);
  if (key === "expiry") return intOr(row.expiry_year, 0);
  if (key === "status") return String(row.expiry_status || row.contract_status || "");
  if (key === "interest") {
    const label = String(resignInterestLabel(row) || "").toLowerCase();
    if (label.startsWith("high")) return 3;
    if (label.startsWith("med")) return 2;
    if (label.startsWith("low")) return 1;
    return 0;
  }
  return 0;
}

function dedupeWire(items) {
  const seen = new Set();
  const out = [];
  for (const n of safeArray(items)) {
    const key = String(n?.text || `${n?.team_id}|${n?.player_id}|${n?.aav_m}`);
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(n);
  }
  return out;
}

const FA_MOOD = {
  waiting: "😴 Waiting for offers",
  weighing: "🤔 Weighing offers",
  holding: "😤 Holding out",
  you: "📞 Thinking about yours",
  signing: "✍ Ready to sign",
};


/* ---- Free agency suspense: your odds board + the Decision Day reveal ---- */
function faChance(r) {
  if (!r) return 0;
  const mood = r.decision_mood || "waiting";
  if (r.offer_leader?.is_user) return mood === "signing" ? 78 : mood === "you" ? 70 : 58;
  const rank = Number(r.your_offer_rank || 0);
  if (rank === 2) return mood === "signing" ? 18 : 30;
  if (rank >= 3) return 10;
  return 0;
}
function faWhen(r) {
  const mood = r?.decision_mood || "waiting";
  if (mood === "signing") return "Decides today";
  if (mood === "you") return "Leaning your way";
  if (mood === "weighing") return "Decision soon";
  if (mood === "holding") return "Holding out for more";
  return "No rush yet";
}

/** Every offer you have on the table, with your odds and how close he is to deciding. */
function FaOfferBoard({ rows, onPick, selectedId }) {
  const mine = safeArray(rows).filter((r) => Number(r.your_offer_rank || 0) > 0)
    .sort((a, b) => faChance(b) - faChance(a));
  if (!mine.length) return null;
  return (
    <section className="fao" aria-label="Your offers on the table">
      <b className="fao-tag">Your offers<br />on the table</b>
      {mine.map((r) => {
        const id = String(r.player_id || r.id);
        const pct = faChance(r);
        const lead = r.offer_leader;
        return (
          <button key={id} type="button" className={`fao-card${String(selectedId) === id ? " is-on" : ""}${r.decision_mood === "signing" ? " is-hot" : ""}`} onClick={() => onPick(id)}>
            <strong>{getPlayerName(r)}</strong>
            <span className="fao-odds"><i style={{ width: `${pct}%` }} /></span>
            <em><b>{pct}%</b> · {lead?.is_user ? "you lead" : lead ? `${lead.team_abbrev} leads` : "no leader"} · {r.competing_clubs || 1} club{Number(r.competing_clubs || 1) === 1 ? "" : "s"}</em>
            <small>{faWhen(r)}</small>
          </button>
        );
      })}
    </section>
  );
}

/** Decision Day: the day's verdicts revealed one at a time. Your targets first, then the big names. */
function FaDecisionNight({ night, onClose }) {
  const beats = React.useMemo(() => {
    if (!night) return [];
    const out = [];
    out.push({ kind: "open", title: `Day ${night.day ?? ""}`, body: night.phaseLabel || "The phones are ringing." });
    for (const r of night.rumours) out.push({ kind: "rumour", title: "Rumour mill", body: r });
    for (const x of night.userSigned) out.push({ kind: "yours", tone: "win", name: x.name, team: night.myAbbr, teamName: night.myName, terms: x.aav_m != null ? `${formatMoney(x.aav_m)} × ${x.years || "?"}y` : "", body: "He's signing with you." });
    for (const x of night.userLost) out.push({ kind: "yours", tone: "loss", name: x.name, team: x.signed_team_abbrev, teamName: x.signed_team_name, terms: x.aav_m != null ? `${formatMoney(x.aav_m)} × ${x.years || "?"}y` : "", body: `He took ${x.signed_team_name || "another club"}'s offer${x.your_aav_m != null ? ` over your ${formatMoney(x.your_aav_m)}` : ""}.` });
    for (const x of night.userRejected) out.push({ kind: "yours", tone: "loss", name: x.name, team: "", teamName: "", terms: "", body: x.feedback || x.reason || "He turned your offer down. He's still out there." });
    for (const x of night.stillOut) out.push({ kind: "yours", tone: "wait", name: x.name, team: "", teamName: "", terms: "", body: `Still deciding. ${faWhen(x)}. Your odds: ${faChance(x)}%.` });
    for (const x of night.big) out.push({ kind: "big", tone: "news", name: x.name, team: x.team_abbrev, teamName: x.team_name, terms: x.aav_m != null ? `${formatMoney(x.aav_m)} × ${x.years || "?"}y` : "", body: `${x.position || ""} · ${x.overall || "?"} OVR${x.why?.detail ? ` · ${x.why.detail}` : ""}` });
    if (out.length === 1) out.push({ kind: "rumour", title: "Quiet day", body: "Nobody signed. Agents are working the phones." });
    return out;
  }, [night]);
  const [i, setI] = React.useState(0);
  const [revealed, setRevealed] = React.useState(false);
  React.useEffect(() => { setI(0); setRevealed(false); }, [night]);
  const beat = beats[i];
  const suspense = beat && (beat.kind === "yours" || beat.kind === "big");
  React.useEffect(() => {
    if (!beat) return undefined;
    setRevealed(!suspense);
    if (!suspense) return undefined;
    const t = setTimeout(() => setRevealed(true), beat.kind === "yours" ? 1400 : 900);
    return () => clearTimeout(t);
  }, [i, beat, suspense]);
  if (!night || !beat) return null;
  const next = () => (i + 1 < beats.length ? setI(i + 1) : onClose());
  return (
    <div className="fadn" role="dialog" aria-modal="true" aria-label="Decision day">
      <div className={`fadn-card is-${beat.kind}${revealed && beat.tone ? ` is-${beat.tone}` : ""}`}>
        <span className="fadn-kicker">{beat.kind === "yours" ? "Your target" : beat.kind === "big" ? "Signing" : beat.title}</span>
        {beat.kind === "open" ? <h2>{beat.title}</h2> : null}
        {suspense ? <h2>{beat.name}</h2> : null}
        {suspense && !revealed ? (
          <div className="fadn-wait"><i /><i /><i /><span>{beat.kind === "yours" ? "His agent is on the line…" : "The deal is coming in…"}</span></div>
        ) : null}
        {suspense && revealed ? (
          <div className="fadn-reveal">
            {beat.team ? <TeamLogoBadge teamLogo={resolveFranchiseTeamLogo({ abbrev: beat.team, team_abbrev: beat.team, name: beat.teamName }, beat.teamName || beat.team)} teamName={beat.teamName || beat.team} size={64} variant="circle" /> : null}
            <div>
              <b>{beat.tone === "win" ? "SIGNED WITH YOU" : beat.tone === "loss" ? (beat.team ? `SIGNS WITH ${beat.team}` : "NO DEAL") : beat.tone === "wait" ? "STILL THINKING" : `${beat.team || ""}`}</b>
              {beat.terms ? <em>{beat.terms}</em> : null}
              <p>{beat.body}</p>
            </div>
          </div>
        ) : null}
        {!suspense ? <p className="fadn-body">{beat.body}</p> : null}
        <footer>
          <small>{i + 1} / {beats.length}</small>
          <button type="button" className="fadn-skip" onClick={onClose}>Skip</button>
          <button type="button" className="fadn-next" onClick={next} disabled={suspense && !revealed}>{i + 1 < beats.length ? "Next" : "Back to the market"}</button>
        </footer>
      </div>
    </div>
  );
}

/** The players everyone is fighting over, as cards: who leads (by HIS ranking), his mood, how close he is. */
function FaFrenzyStrip({ rows, onPick, selectedId }) {
  const hot = safeArray(rows)
    .filter((r) => Number(r.competing_clubs || 0) >= 2 && !r._offerSheet)
    .sort((a, b) => (Number(b.competing_clubs || 0) - Number(a.competing_clubs || 0)) || (Number(getPlayerOverall(b) || 0) - Number(getPlayerOverall(a) || 0)))
    .slice(0, 5);
  if (!hot.length) return null;
  return (
    <section className="faf" aria-label="Bidding wars">
      <b className="faf-tag">🔥 Bidding<br />wars</b>
      {hot.map((r) => {
        const id = String(r.player_id || r.id);
        const lead = r.offer_leader;
        const top = safeArray(r.competing_offers).slice(0, 3);
        return (
          <button key={id} type="button" className={`faf-card${String(selectedId) === id ? " is-on" : ""}${lead?.is_user ? " is-yours" : ""}`} onClick={() => onPick(id)}>
            <span className="faf-card__top">
              <i className="faf-ovr">{getPlayerOverall(r) ?? "—"}</i>
              <strong>{getPlayerName(r)}</strong>
              <em>{r.competing_clubs} clubs</em>
            </span>
            <span className="faf-race">
              {top.map((o) => (
                <span key={o.team_id} className={o.is_user ? "is-you" : ""}>
                  <TeamLogoBadge
                    teamLogo={resolveFranchiseTeamLogo({ abbrev: o.team_abbrev, team_abbrev: o.team_abbrev, name: o.team_name }, o.team_name || o.team_abbrev)}
                    teamName={o.team_name || o.team_abbrev}
                    size={18}
                    variant="circle"
                  />
                  <i><s style={{ width: `${Math.max(8, Number(o.value_pct) || 0)}%` }} /></i>
                </span>
              ))}
            </span>
            <span className="faf-card__foot">
              <i className={`fab-mood is-${r.decision_mood || "waiting"}`}>{FA_MOOD[r.decision_mood || "waiting"]}</i>
              {lead ? <b>{lead.is_user ? "You lead" : `${lead.team_abbrev} leads`}</b> : null}
            </span>
          </button>
        );
      })}
    </section>
  );
}

function FaSigningRow({ prefix, row, tone }) {
  const abbrev = row.team_abbrev || "";
  return (
    <div className={`${prefix}-day-row${tone ? ` is-${tone}` : ""}`}>
      <TeamLogoBadge
        teamLogo={resolveFranchiseTeamLogo(
          { abbrev, team_abbrev: abbrev, name: row.team_name },
          row.team_name || abbrev
        )}
        teamName={row.team_name || abbrev}
        size={26}
        variant="circle"
      />
      <div className={`${prefix}-day-main`}>
        <strong>{row.name || row.player_id}{row.why?.stamp ? <i className={`faw-why is-${row.why.tag}`} title={row.why.label}>{row.why.stamp}</i> : null}</strong>
        <em>
          {[row.position, row.overall ? `${row.overall} OVR` : null].filter(Boolean).join(" · ")}
          {" → "}
          {row.team_name || abbrev || "—"}
        </em>
        {row.why?.detail ? <small className="faw-why-detail">{row.why.detail}{row.why.offers > 1 ? ` · ${row.why.offers} offers` : ""}</small> : null}
      </div>
      <span className={`${prefix}-day-terms`}>
        {row.aav_m != null ? formatMoney(row.aav_m) : "—"}
        <i>× {row.years || "?"}y</i>
      </span>
    </div>
  );
}

/** The market wire: a scrolling ticker of signings and a BREAKING card for the day's big one. */
function FaWire({ signings, day }) {
  const rows = safeArray(signings).filter((r) => r && (r.name || r.player_id));
  if (!rows.length) return null;
  const big = [...rows].sort((a, b) => Number(b.overall || 0) - Number(a.overall || 0))[0];
  const breaking = Number(big?.overall || 0) >= 85 ? big : null;
  const loop = rows.slice(0, 14);
  return (
    <div className="fawire">
      {breaking ? (
        <div className="fawire-break" role="status">
          <span className="fawire-break__tag">Breaking</span>
          <TeamLogoBadge
            teamLogo={resolveFranchiseTeamLogo({ abbrev: breaking.team_abbrev, team_abbrev: breaking.team_abbrev, name: breaking.team_name }, breaking.team_name || breaking.team_abbrev)}
            teamName={breaking.team_name || breaking.team_abbrev}
            size={34}
            variant="circle"
          />
          <p>
            <strong>{breaking.name}</strong> ({breaking.position}, {breaking.overall} OVR) signs with the {breaking.team_name || breaking.team_abbrev}
            {breaking.aav_m != null ? <b> {formatMoney(breaking.aav_m)} × {breaking.years || "?"}</b> : null}
            {breaking.why?.detail ? <span className="fawire-break__why"><i className={`faw-why is-${breaking.why.tag}`}>{breaking.why.stamp}</i> {breaking.why.detail}</span> : null}
          </p>
        </div>
      ) : null}
      <div className="fawire-tape" aria-label={`Signings${day ? ` · day ${day}` : ""}`}>
        <span className="fawire-tape__label">{day ? `Day ${day}` : "The wire"}</span>
        <div className="fawire-tape__track">
          <div className="fawire-tape__run" style={{ animationDuration: `${Math.max(18, loop.length * 5)}s` }}>
            {[...loop, ...loop].map((r, i) => (
              <span key={`${r.player_id || r.name}-${i}`} className={Number(r.overall || 0) >= 85 ? "is-big" : ""}>
                <b>{r.team_abbrev || "—"}</b> {r.name} <em>{r.overall ? `${r.overall}` : ""}</em> {r.aav_m != null ? formatMoney(r.aav_m) : ""}{r.why?.stamp ? <u> · {r.why.stamp}</u> : null}
              </span>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}

function FaSocialPost({ prefix, post }) {
  const name = post.author_name || "Puckr";
  const handle = post.handle || "";
  const color = post.author_color || null;
  const verified = Boolean(post.verified);
  const initials = String(name)
    .split(/\s+/)
    .map((w) => w[0])
    .join("")
    .slice(0, 2)
    .toUpperCase();
  return (
    <article className={`${prefix}-social-post`}>
      <span className={`${prefix}-social-avatar`} style={color ? { background: color } : undefined}>
        {initials}
      </span>
      <div>
        <header>
          <strong>{name}</strong>
          {verified ? <i className={`${prefix}-social-check`}>✓</i> : null}
          <span>{handle}</span>
          {post.time ? <span>· {post.time}</span> : null}
        </header>
        <p>{post.text}</p>
      </div>
    </article>
  );
}

function rightsTag(row) {
  const s = String(row?.ufaOrRfa || row?.status || row?.expiry_status || "").toUpperCase();
  if (s.includes("RFA")) return "RFA";
  if (s.includes("UFA")) return "UFA";
  return null;
}

function RightsBadge({ prefix, row }) {
  const tag = rightsTag(row);
  if (!tag) return null;
  return (
    <span
      className={`${prefix}-rights-badge is-${tag.toLowerCase()}`}
      title={
        tag === "RFA"
          ? "Restricted free agent: his club holds his rights (offer sheet / qualifying offer)"
          : "Unrestricted free agent: free to sign anywhere"
      }
    >
      {tag}
    </span>
  );
}

const OVERSEAS_LEAGUES = ["KHL", "SHL", "LIIGA", "NL", "DEL", "CZE", "EXTRALIGA", "SM-LIIGA", "AHL-EU"];
export function overseasLeague(row) {
  if (!row) return "";
  const pool = String(row.fa_pool || "").toLowerCase();
  const lg = String(row.overseas_league || row.current_league || "").toUpperCase();
  if (pool === "overseas") return lg || "EUR";
  if (lg && OVERSEAS_LEAGUES.some((x) => lg.includes(x))) return lg;
  return "";
}

function OverseasBadge({ prefix, row }) {
  const lg = overseasLeague(row);
  if (!lg) return null;
  const club = row.overseas_club || row.current_team || row.previous_team || "";
  return (
    <span className={`${prefix}-overseas-badge`} title={`Coming from overseas: ${lg}${club && club !== lg ? ` · ${club}` : ""}`}>
      <i aria-hidden="true">✈</i>{lg}
    </span>
  );
}

const FA_PAGE = 50;

function offerSheetCompensation(tiers, aavM) {
  const aav = Number(aavM) || 0;
  const sorted = safeArray(tiers)
    .filter((t) => t && t.tier !== "none")
    .sort((a, b) => Number(b.aav_floor_m || 0) - Number(a.aav_floor_m || 0));
  const hit = sorted.find((t) => aav >= Number(t.aav_floor_m || 0));
  return hit ? hit.label || safeArray(hit.rounds).join(", ") : "No compensation";
}

/** Wire rows: domestic free agents plus European players NHL clubs can sign today. */
function withOverseasRows(domestic, overseas) {
  const out = [...safeArray(domestic)];
  const seen = new Set(out.map((p) => String(p.player_id || p.id)));
  for (const p of safeArray(overseas)) {
    const id = String(p.player_id || p.id);
    if (!seen.has(id)) {
      seen.add(id);
      out.push(p);
    }
  }
  return out;
}

export function FreeAgencyEventMenu({
  franchiseState = {},
  eventData = {},
  onContinue,
  onBack,
  onReopenStage,
  standalone = false,
  ctaLabel: ctaLabelProp,
}) {
  const prefix = "fa";
  const { mergeFranchiseState, setFranchiseEventForceOpen } = useGameUI();
  const phase = String(franchiseState?.phase || franchiseState?.season_phase || "").toLowerCase();
  const inOffseasonWire =
    phase === "offseason" && String(franchiseState?.offseason_stage || "") === "free_agency";
  const ctaLabel =
    ctaLabelProp ||
    (standalone || !inOffseasonWire ? "Back to Hub" : "Continue to New Season");
  const continueHandler =
    typeof onContinue === "function"
      ? onContinue
      : standalone
        ? onBack
        : inOffseasonWire
          ? onContinue
          : onBack;
  const initialMarket =
    pickFranchiseData(franchiseState, eventData, [
      "free_agency_market",
      "offseason.free_agency_market",
    ]) ||
    franchiseState?.free_agency_market ||
    {};
  const [market, setMarket] = React.useState(initialMarket);
  const [rows, setRows] = React.useState(() => {
    const full =
      safeArray(initialMarket.free_agents).length > 0
        ? withOverseasRows(initialMarket.free_agents, initialMarket.overseas_free_agents)
        : safeArray(
            pickFranchiseData(franchiseState, eventData, ["free_agents", "offseason.free_agents"])
          );
    if (full.length) return full;
    return safeArray(initialMarket.major_available);
  });
  const [filter, setFilter] = React.useState("all");
  const [sortKey, setSortKey] = React.useState("overall");
  const [faVisible, setFaVisible] = React.useState(FA_PAGE);
  const [search, setSearch] = React.useState("");
  const [faAttr, setFaAttr] = React.useState("");
  const [dossierId, setDossierId] = React.useState("");
  const [faAttrMin, setFaAttrMin] = React.useState("");
  const watchKey = `fa-watch-${franchiseState?.season_calendar_year || franchiseState?.season || "now"}`;
  const [watch, setWatch] = React.useState(() => {
    try {
      const raw = window.localStorage.getItem(watchKey);
      return new Set(raw ? JSON.parse(raw) : []);
    } catch (e) {
      return new Set();
    }
  });
  const [selectedId, setSelectedId] = React.useState(null);
  const [busy, setBusy] = React.useState(false);
  const [error, setError] = React.useState("");
  const [feedback, setFeedback] = React.useState("");
  const [response, setResponse] = React.useState(null);
  const [dealPopup, setDealPopup] = React.useState(null);
  const [faDetail, setFaDetail] = React.useState(null);
  const [faDetailLoading, setFaDetailLoading] = React.useState(false);
  const [offerAav, setOfferAav] = React.useState("");
  const [offerYears, setOfferYears] = React.useState("2");
  const [offerNtc, setOfferNtc] = React.useState(false);
  const [offerNtcModified, setOfferNtcModified] = React.useState(false);
  const [offerNmc, setOfferNmc] = React.useState(false);
  const [nhlRoster, setNhlRoster] = React.useState(false);
  const offerNtcMode = offerNmc ? "NONE" : offerNtc ? (offerNtcModified ? "MODIFIED" : "FULL") : "NONE";
  const [offerBonus, setOfferBonus] = React.useState("0");
  // Open on what he actually wants from THIS club; snap to the agent's first read
  // unless the GM has already moved a control.
  const faTouchedRef = React.useRef(false);
  const [faSideTab, setFaSideTab] = React.useState("agent");
  const faSnappedRef = React.useRef(false);
  const [contractCategory, setContractCategory] = React.useState("nhl_one_way");
  const [faMeetingRev, setFaMeetingRev] = React.useState(0);
  // The negotiation opens as its own full-screen room; the side desk is a short preview.
  const [faRoom, setFaRoom] = React.useState(false);
  const [faChat, setFaChat] = React.useState([]);
  React.useEffect(() => {
    setFaChat([]);
    if (!selectedId) setFaRoom(false);
  }, [selectedId]);
  const [railTab, setRailTab] = React.useState("today");
  const [dayReport, setDayReport] = React.useState(null);
  const [night, setNight] = React.useState(null);
  const [socialRev, setSocialRev] = React.useState(0);
  const [social, setSocial] = React.useState({ posts: [], loading: false, error: "" });

  // Stale empty market payloads (version stamped, 0 agents) left the Wire blank.
  // Always refresh from the desk so overseas / July 1 pools appear.
  React.useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const res = await getFreeAgencyDesk();
        if (cancelled || !res) return;
        const next = applyMarketPayload(res);
        if (!next && safeArray(res?.free_agency_market?.free_agents).length) {
          setRows(withOverseasRows(res.free_agency_market.free_agents, res.free_agency_market.overseas_free_agents));
        }
        if (res?.free_agency_market) {
          setMarket((prev) => ({ ...(prev || {}), ...res.free_agency_market }));
        }
      } catch {
        /* keep local market */
      }
    })();
    return () => {
      cancelled = true;
    };
    // Mount / stage open only — applyMarketPayload is stable enough for this pass.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // The Social rail renders <EventMediaBar event="fa">, which loads its own posts.

  const bonus = market.signing_bonus || {};
  const bonusAllowed = Boolean(bonus.eligible);
  const recent = safeArray(market.recent_league_signings);
  const news = safeArray(market.market_news);
  const capSnap = market.cap_snapshot || {};
  const capSpace = Number(
    capSnap.usable_cap_space_m ?? market.cap_space_m ?? 0
  );
  const slots = market.contract_slots || {};
  const offerSheetInfo = market.offer_sheets || {};
  const sheetTargets = React.useMemo(
    () => safeArray(market?.offer_sheets?.targets).map((t) => ({ ...t, _offerSheet: true })),
    [market]
  );
  const ownRfas = React.useMemo(
    () => safeArray(market?.own_rfas).map((t) => ({ ...t, _ownRfa: true })),
    [market]
  );
  const [ownRfaBusy, setOwnRfaBusy] = React.useState(false);
  const [ownRfaNote, setOwnRfaNote] = React.useState("");
  const qualifyOwnRfa = async (row) => {
    if (!row || ownRfaBusy) return;
    setOwnRfaBusy(true);
    setOwnRfaNote("");
    try {
      const res = await qualifyRfa({ player_id: row.player_id });
      setOwnRfaNote(res?.message || res?.reason || (res?.ok ? "Qualifying offer tendered. His rights are yours." : "Couldn't qualify him."));
      const desk = await getFreeAgencyDesk();
      if (desk?.free_agency_market) setMarket((prev) => ({ ...(prev || {}), ...desk.free_agency_market }));
    } catch (e) {
      setOwnRfaNote(String(e?.message || "Couldn't qualify him."));
    } finally {
      setOwnRfaBusy(false);
    }
  };
  const selected =
    (filter === "offersheet" ? sheetTargets : filter === "myrfa" ? ownRfas : rows).find(
      (p) => String(p.player_id || p.id) === String(selectedId)
    ) ||
    rows.find((p) => String(p.player_id || p.id) === String(selectedId)) ||
    null;
  const isOfferSheet = Boolean(selected?._offerSheet);
  const minSalaryM = Number(bonus.min_salary_m || 0.85);
  // The detail payload carries a projected ask; the board row carries the live
  // market ask the player negotiates from. Keep the board's ask fields.
  const deskPlayer = faDetail?.free_agent
    ? {
        ...selected,
        ...faDetail.free_agent,
        askingAav: selected?.askingAav,
        asking_aav: selected?.asking_aav,
        ask_aav_m: selected?.ask_aav_m,
        askingTerm: selected?.askingTerm,
        asking_term: selected?.asking_term,
        wants_clause: selected?.wants_clause,
        bonus_demand_label: selected?.bonus_demand_label,
        bonus_demand_pct: selected?.bonus_demand_pct,
      }
    : selected;

  React.useEffect(() => {
    if (!selectedId) {
      setFaDetail(null);
      setFaDetailLoading(false);
      return undefined;
    }
    let cancelled = false;
    setFaDetail(null);
    if (filter === "offersheet" || filter === "myrfa") {
      setFaDetailLoading(false);
      return undefined;
    }
    setFaDetailLoading(true);
    getFreeAgentDetail(selectedId)
      .then((res) => {
        if (!cancelled) setFaDetail(res && res.ok ? res : null);
      })
      .catch(() => {
        if (!cancelled) setFaDetail(null);
      })
      .finally(() => {
        if (!cancelled) setFaDetailLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedId, filter]);

  React.useEffect(() => {
    if (!selected) return;
    const ask =
      selected.askingAav ??
      selected.asking_aav_m ??
      selected.ask_aav_m ??
      selected.asking_price ??
      selected.want_aav_m;
    setOfferAav(ask != null ? String(Number(ask).toFixed(3)) : "1.000");
    const term = Number(selected.askingTerm || selected.asking_term || selected.want_years || 2);
    setOfferYears(String(term));
    const wants = String(selected.wants_clause || "None").toUpperCase();
    setOfferNmc(wants === "NMC");
    setOfferNtc(wants === "NTC" || wants === "M-NTC" || wants === "NMC");
    setOfferNtcModified(wants === "M-NTC");
    const bonusPct = Number(selected.bonus_demand_pct || 0);
    setOfferBonus(
      bonusPct > 0 && ask != null && bonusAllowed
        ? (Math.ceil(Number(ask) * term * bonusPct * 40) / 40).toFixed(3)
        : "0"
    );
    setNhlRoster(false);
    setError("");
    setFeedback("");
    setResponse(null);
    faTouchedRef.current = false;
    faSnappedRef.current = false;
  }, [selected?.player_id || selected?.id]); // eslint-disable-line react-hooks/exhaustive-deps

  const offerAavNum = Number(offerAav) || 0;
  const maxTermUfa = Math.max(1, Number(bonus.max_term_ufa || 6));
  const termOptionsUfa = Array.from({ length: maxTermUfa }, (_, i) => i + 1);
  const offerYearsNum = Math.min(maxTermUfa, Math.max(1, parseInt(offerYears, 10) || 1));
  const bonusCapM = bonusAllowed
    ? Math.floor(offerAavNum * offerYearsNum * Number(bonus.max_bonus_pct || 0) * 40) / 40
    : 0;
  const offerBonusNum = Math.min(bonusCapM, Math.max(0, Number(offerBonus) || 0));
  const offerCapHitNum = computeOfferCapHitM(offerAavNum, offerYearsNum, offerBonusNum);
  const capProj = projectNegotiationCap({
    capSnapshot: capSnap,
    playerRow: deskPlayer || {},
    offerCapHitM: offerCapHitNum,
    replaceCurrentHit: false,
  });
  const projectedSpace = capProj.projectedAfterM;
  const negoInterest = Number(response?.evaluation?.interest ?? response?.player_response?.interest ?? 0) || 0;
  // The accept line is the server's (52-60, lower late in the market), not a fixed 62.
  const negoAcceptCut = Number(response?.evaluation?.accept_cut ?? response?.player_response?.accept_cut) || 62;
  const negoWillAccept = response?.evaluation?.accepted != null ? Boolean(response.evaluation.accepted) : negoInterest >= negoAcceptCut;
  const negoTalks = response?.talks || response?.evaluation?.talks || null;
  const negoFeedback =
    response?.player_response?.feedback ||
    response?.evaluation?.reason ||
    response?.player_response?.clause_note ||
    null;

  React.useEffect(() => {
    if (!selected?.player_id && !selected?.id) return undefined;
    if (selected?._offerSheet) {
      setResponse(null);
      return undefined;
    }
    let cancelled = false;
    const t = window.setTimeout(async () => {
      try {
        const result = await evaluateContractOffer({
          player_id: selected.player_id || selected.id,
          aav_m: offerAavNum,
          years: offerYearsNum,
          ntc: offerNtcMode === "FULL" || offerNtcMode === "MODIFIED",
          ntc_mode: offerNtcMode,
          m_ntc: offerNtcMode === "MODIFIED",
          nmc: offerNmc,
          signing_bonus_m: offerBonusNum,
          contract_category: contractCategory,
          two_way: contractCategory === "nhl_two_way",
          nhl_roster: nhlRoster,
          nhl_only: nhlRoster,
          context: "ufa",
        });
        if (cancelled || !result?.evaluation) return;
        if (!faSnappedRef.current && !faTouchedRef.current) {
          faSnappedRef.current = true;
          const ev = result.evaluation || {};
          const price = Number(ev.team_ask_aav_m ?? ev.want_aav_m);
          const term = Number(ev.want_years);
          const want = String(ev.preferred_clause || "None").toUpperCase();
          const wantNmc = want === "NMC";
          const wantNtc = want === "NTC" || want === "M-NTC" || want === "NMC";
          const wantMod = want === "M-NTC";
          const moved =
            (Number.isFinite(price) && price > 0 && Math.abs(price - offerAavNum) >= 0.01)
            || (Number.isFinite(term) && term > 0 && Math.round(term) !== offerYearsNum)
            || wantNmc !== offerNmc || wantNtc !== offerNtc || wantMod !== offerNtcModified;
          if (moved) {
            if (Number.isFinite(price) && price > 0) setOfferAav(price.toFixed(3));
            if (Number.isFinite(term) && term > 0) setOfferYears(String(Math.max(1, Math.round(term))));
            setOfferNmc(wantNmc);
            setOfferNtc(wantNtc);
            setOfferNtcModified(wantMod);
            return;
          }
        }
        setResponse(result);
      } catch {
        /* ignore */
      }
    }, 220);
    return () => {
      cancelled = true;
      window.clearTimeout(t);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedId, offerAav, offerYears, offerNtcMode, offerNmc, offerBonus, contractCategory, nhlRoster, faMeetingRev]);

  // Sent here from the European leagues screen: open that player's negotiation room.
  React.useEffect(() => {
    let want = null;
    try { want = window.sessionStorage.getItem("nhl_fa_focus_player"); } catch (_) { want = null; }
    if (!want || !Array.isArray(rows) || !rows.length) return;
    const hit = rows.find((p) => String(p.player_id || p.id) === String(want));
    if (!hit) return;
    try { window.sessionStorage.removeItem("nhl_fa_focus_player"); } catch (_) { /* ignore */ }
    setSelectedId(String(hit.player_id || hit.id));
    setFaRoom(true);
  }, [rows]); // eslint-disable-line react-hooks/exhaustive-deps

  const filtered = React.useMemo(() => {
    let list = filter === "offersheet" ? [...sheetTargets] : filter === "myrfa" ? [...ownRfas] : [...rows];
    const q = search.trim().toLowerCase();
    if (q) {
      list = list.filter((p) => {
        const blob = [
          getPlayerName(p),
          getPlayerPosition(p),
          p.previous_team,
          p.current_team,
          p.nationality,
          p.previous_team_abbrev,
        ]
          .filter(Boolean)
          .join(" ")
          .toLowerCase();
        return blob.includes(q);
      });
    }
    if (filter === "F") {
      list = list.filter((p) =>
        ["C", "LW", "RW", "W", "F"].includes(String(getPlayerPosition(p)).toUpperCase())
      );
    } else if (filter === "D") {
      list = list.filter((p) => ["D", "LD", "RD"].includes(String(getPlayerPosition(p)).toUpperCase()));
    } else if (filter === "G") {
      list = list.filter((p) => String(getPlayerPosition(p)).toUpperCase() === "G");
    } else if (filter === "elite") {
      list = list.filter((p) => Number(getPlayerOverall(p) || 0) >= 86);
    } else if (filter === "top6") {
      list = list.filter((p) => Number(getPlayerOverall(p) || 0) >= 82);
    } else if (filter === "cheap") {
      // Honest "cheap" = players who will actually take short money, not stars
      // with a low mirage ask / listed AAV they would never accept.
      list = list.filter((p) => {
        const ovr = Number(getPlayerOverall(p) || 0);
        const ask = Number(p.askingAav ?? p.asking_aav_m ?? p.ask_aav_m ?? 99);
        const minAccept = Number(
          p.min_acceptable_aav_m ?? p.minimum_acceptance ?? p.fair_aav_m ?? ask
        );
        const willing = Math.min(ask, minAccept);
        if (ovr >= 82) return false;
        return willing <= 2.5;
      });
    } else if (filter === "vet") {
      list = list.filter((p) => Number(p.age || 0) >= 32);
    } else if (filter === "ufa") {
      list = list.filter((p) => String(p.ufaOrRfa || p.status || "").toUpperCase() === "UFA");
    } else if (filter === "rfa") {
      list = list.filter((p) => String(p.ufaOrRfa || p.status || "").toUpperCase() === "RFA");
    } else if (filter === "young") {
      list = list.filter((p) => Number(p.age || 0) <= 26);
    } else if (filter === "watch") {
      list = list.filter((p) => watch.has(String(p.player_id || p.id)));
    } else if (filter === "overseas") {
      list = list.filter((p) => Boolean(overseasLeague(p)));
    } else if (filter === "hot") {
      list = list.filter((p) => Number(p.market_offers || p.competing_clubs || 0) >= 2);
    }
    if (faAttr) {
      const min = Number(faAttrMin);
      list = list.filter((p) => {
        const v = attrValue(p, faAttr);
        if (v == null) return false;
        return faAttrMin === "" || !Number.isFinite(min) || v >= min;
      });
    }
    const potOf = (p) => {
      const v = Number(p.potential ?? p.pot ?? p.potential_score ?? 0);
      return Number.isFinite(v) ? v : 0;
    };
    if (sortKey === "potential" || sortKey === "attr" || sortKey === "height") {
      const val = (p) =>
        sortKey === "potential"
          ? potOf(p)
          : sortKey === "height"
            ? attrValue(p, "ht") ?? 0
            : attrValue(p, faAttr || "phy") ?? -1;
      list.sort(
        (a, b) =>
          val(b) - val(a) ||
          Number(getPlayerOverall(b) || 0) - Number(getPlayerOverall(a) || 0) ||
          String(getPlayerName(a)).localeCompare(String(getPlayerName(b)))
      );
      return list;
    }
    const dir = sortKey === "age" || sortKey === "ask" ? 1 : -1;
    list.sort((a, b) => {
      const av =
        sortKey === "age"
          ? Number(a.age || 0)
          : sortKey === "ask"
            ? Number(a.askingAav ?? a.asking_aav_m ?? a.ask_aav_m ?? a.want_aav_m ?? 0)
            : sortKey === "interest"
              ? Number(a.interest_to_user || 0)
              : Number(getPlayerOverall(a) || 0);
      const bv =
        sortKey === "age"
          ? Number(b.age || 0)
          : sortKey === "ask"
            ? Number(b.askingAav ?? b.asking_aav_m ?? b.ask_aav_m ?? b.want_aav_m ?? 0)
            : sortKey === "interest"
              ? Number(b.interest_to_user || 0)
              : Number(getPlayerOverall(b) || 0);
      if (av === bv) return String(getPlayerName(a)).localeCompare(String(getPlayerName(b)));
      return av < bv ? -1 * (sortKey === "age" || sortKey === "ask" ? 1 : dir) : 1 * (sortKey === "age" || sortKey === "ask" ? 1 : dir);
    });
    return list;
  }, [rows, sheetTargets, ownRfas, filter, search, sortKey, watch, faAttr, faAttrMin]);
  React.useEffect(() => {
    setFaVisible(FA_PAGE);
  }, [filter, search, sortKey, faAttr, faAttrMin]);
  const onFaListScroll = React.useCallback((e) => {
    const el = e.currentTarget;
    if (el.scrollTop + el.clientHeight >= el.scrollHeight - 240) {
      setFaVisible((v) => (v < filtered.length ? v + FA_PAGE : v));
    }
  }, [filtered.length]);
  // Built once per list change: typing an offer must not re-render every row and face.
  const faListRows = React.useMemo(
    () => filtered.slice(0, faVisible).map((p, i) => {
                  const id = String(p.player_id || p.id || i);
                  const active = String(selectedId) === id;
                  const prevAbbr = p.previous_team_abbrev || p.rights_team_abbrev || "";
                  const prevName = p.previous_team || p.current_team || prevAbbr || "FA";
                  const logos = safeArray(p.interested_teams).slice(0, 4);
                  // (interest label retired from the row: the mood, meter and fit say more)
                  return (
                    <button
                      key={id}
                      type="button"
                      className={`${prefix}-fa-row${active ? " is-selected" : ""}`}
                      onClick={() => setSelectedId(id)}
                      onDoubleClick={() => { setSelectedId(id); setFaRoom(true); }}
                    >
                      <span className={`${prefix}-fa-prev`} title={prevName || undefined}>
                        <PlayerHeadshot player={ensurePlayerHeadshotFields({ ...p, id, player_id: id })} size="xs" />
                      </span>
                      <span className={`${prefix}-fa-row-body`}>
                        <strong>
                          {getPlayerName(p)} <RightsBadge prefix={prefix} row={p} /> <OverseasBadge prefix={prefix} row={p} />
                        </strong>
                        <em>
                          {[
                            getPlayerPosition(p),
                            p.age != null ? `Age ${p.age}` : null,
                            p._offerSheet ? `Rights: ${p.rights_team_abbrev || p.rights_team_name || "—"}` : prevAbbr || null,
                          ]
                            .filter(Boolean)
                            .join(" · ")}
                        </em>
                        <span className={`${prefix}-fa-row-meta`}>
                          {p._ownRfa
                            ? p.qualified
                              ? `Qualified · QO ${formatMoney(p.tender_aav_m ?? p.qualifying_offer_aav_m)} · rights held`
                              : `Not qualified · QO would be ${formatMoney(p.qualifying_offer_aav_m)}`
                            : p._offerSheet
                            ? p.offer_sheet_pending
                              ? p.offer_sheet_by_user
                                ? "Your offer sheet is pending"
                                : "Offer sheet pending from another club"
                              : `Qualified · QO ${formatMoney(p.qualifying_offer_aav_m)}`
                            : (
                              <>
                                <i className={`fab-mood is-${p.decision_mood || "waiting"}`}>{FA_MOOD[p.decision_mood || "waiting"]}</i>
                                <i className="fab-meter" title="How close he is to signing"><s style={{ width: `${Math.round((Number(p.decision_meter) || 0) * 100)}%` }} /></i>
                                {p.destination_fit?.label ? <i className={`fab-fit${Number(p.destination_fit?.score) >= 1.5 ? " is-good" : Number(p.destination_fit?.score) <= -2 ? " is-bad" : ""}`}>{p.destination_fit.label}</i> : null}
                              </>
                            )}
                        </span>
                      </span>
                      <span className={`${prefix}-fa-intel`}>
                        {p.interest_to_user != null ? (
                          <span className={`${prefix}-fa-int ${interestTone(p.interest_to_user)}`} title="How interested he is in signing with you">
                            <b>{Math.round(Number(p.interest_to_user))}</b>
                            <i>Interest · {p.interest_to_user_label || "—"}</i>
                          </span>
                        ) : null}
                        <span className={`${prefix}-fa-facts`}>
                          {lastSeasonLine(p) ? <em>{lastSeasonLine(p)}</em> : null}
                          <small>
                            {[
                              Number(p.competing_clubs || 0) > 0 ? `${p.competing_clubs} club${Number(p.competing_clubs) === 1 ? "" : "s"} in` : "No offers yet",
                              p.askingTerm || p.asking_term ? `${p.askingTerm || p.asking_term}-yr ask` : null,
                              sizeLine(p) || null,
                            ].filter(Boolean).join(" · ")}
                          </small>
                        </span>
                        <span
                          role="button"
                          tabIndex={0}
                          className={`${prefix}-fa-file`}
                          title="Open his player file"
                          onClick={(e) => { e.stopPropagation(); setDossierId(id); }}
                          onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); e.stopPropagation(); setDossierId(id); } }}
                        >
                          File
                        </span>
                      </span>
                      <span className={`${prefix}-fa-rating`}>
                        <span>
                          <b>{getPlayerOverall(p) ?? "—"}</b>
                          <i>OVR</i>
                          {getOverallModifierBadge(p) ? <em className="ovr-mod-badge">{getOverallModifierBadge(p)}</em> : null}
                        </span>
                        <span className="is-pot">
                          <b>{p.potential ?? p.pot ?? "—"}</b>
                          <i>POT</i>
                        </span>
                        {faAttr ? (
                          <span className="is-attr" title={faAttr === "ht" || faAttr === "wt" ? sizeLine(p) : attrLabel(faAttr)}>
                            <b>{attrValue(p, faAttr) ?? "—"}</b>
                            <i>{faAttr === "ht" ? "CM" : faAttr === "wt" ? "KG" : String(faAttr).toUpperCase()}</i>
                          </span>
                        ) : null}
                      </span>
                      <span className={`${prefix}-fa-logos`}>
                        {p.your_offer_rank ? (
                          <i className={`fab-lead${p.offer_leader?.is_user ? " is-lead" : " is-behind"}`}>{p.offer_leader?.is_user ? "YOU LEAD" : `YOU #${p.your_offer_rank}`}</i>
                        ) : null}
                        {logos.map((t) => (
                          <TeamLogoBadge
                            key={t.team_id || t.team_abbrev}
                            teamLogo={resolveFranchiseTeamLogo(
                              {
                                abbrev: t.team_abbrev,
                                team_abbrev: t.team_abbrev,
                                name: t.team_name,
                              },
                              t.team_name || t.team_abbrev
                            )}
                            teamName={t.team_name || t.team_abbrev}
                            size={18}
                            variant="circle"
                          />
                        ))}
                      </span>
                      <span className={`${prefix}-fa-ask`}>
                        {formatMoney(p.askingAav ?? p.asking_aav_m ?? p.ask_aav_m ?? p.want_aav_m)}
                      </span>
                      <span
                        className={`${prefix}-fa-star${watch.has(id) ? " is-on" : ""}`}
                        onClick={(e) => {
                          e.stopPropagation();
                          toggleWatch(id);
                        }}
                        role="presentation"
                      >
                        ★
                      </span>
                    </button>
                  );
                }),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [filtered, faVisible, selectedId, watch, faAttr, prefix]
  );

  const applyMarketPayload = (result) => {
    const nextMarket = result?.free_agency_market;
    const officeSnap = result?.office?.cap_snapshot || result?.office?.team_cap;
    if (nextMarket && typeof nextMarket === "object") {
      const usable =
        officeSnap?.usable_cap_space_m ??
        nextMarket.cap_space_m ??
        nextMarket.cap_snapshot?.usable_cap_space_m;
      setMarket({
        ...nextMarket,
        ...(usable != null
          ? {
              cap_space_m: Number(usable),
              cap_snapshot: officeSnap || nextMarket.cap_snapshot || {
                ...(nextMarket.cap_snapshot || {}),
                usable_cap_space_m: Number(usable),
              },
            }
          : {}),
      });
    } else if (officeSnap) {
      setMarket((prev) => ({
        ...prev,
        cap_space_m: Number(officeSnap.usable_cap_space_m ?? prev.cap_space_m ?? 0),
        cap_snapshot: officeSnap,
      }));
    }
    const nextRows = withOverseasRows(
      safeArray(result?.free_agents).length > 0 ? result.free_agents : nextMarket?.free_agents,
      nextMarket?.overseas_free_agents
    );
    // Always sync the list when the desk returns an explicit free_agents array
    // (including empty after a refresh that still needs overseas top-up).
    if (Array.isArray(result?.free_agents) || Array.isArray(nextMarket?.free_agents)) {
      setRows(nextRows);
      return nextRows;
    }
    if (nextMarket?.major_available) {
      const major = safeArray(nextMarket.major_available);
      setRows(major);
      return major;
    }
    return null;
  };

  const advanceDay = async (days = 1) => {
    if (busy) return;
    setBusy(true);
    setError("");
    const myTargetsBefore = safeArray(rows).filter((r) => Number(r.your_offer_rank || 0) > 0);
    try {
      const result = await advanceFreeAgencyDay(days);
      applyMarketPayload(result);
      const userSigned = safeArray(result?.user_resolve?.signed);
      const dayEvents = result?.free_agency_market?.day_events || {};
      const userLost = safeArray(dayEvents.user_lost);
      const lostIds = new Set(userLost.map((x) => String(x.player_id)));
      const userRejected = safeArray(result?.user_resolve?.rejected).filter(
        (x) => !lostIds.has(String(x.player_id))
      );
      const cpuSigned = safeArray(dayEvents.recent_signings);
      setDayReport({
        day: result?.day || result?.free_agency_market?.fa_market_day,
        days: days,
        signings: cpuSigned,
        userSigned,
        userLost,
        userRejected,
      });
      setRailTab("today");
      setSocialRev((v) => v + 1);
      {
        const resolved = new Set([...userSigned, ...userLost, ...userRejected].map((x) => String(x.player_id)));
        const after = safeArray(result?.free_agency_market?.free_agents);
        const byId = new Map(after.map((p) => [String(p.player_id || p.id), p]));
        const stillOut = myTargetsBefore.filter((r) => !resolved.has(String(r.player_id || r.id)) && byId.has(String(r.player_id || r.id))).map((r) => byId.get(String(r.player_id || r.id)));
        const big = [...cpuSigned].filter((x) => Number(x.overall || 0) >= 80 && !resolved.has(String(x.player_id))).sort((a, b) => Number(b.overall || 0) - Number(a.overall || 0)).slice(0, 4);
        const rumours = after.filter((p) => p.decision_mood === "signing" && !resolved.has(String(p.player_id || p.id))).sort((a, b) => Number(getPlayerOverall(b) || 0) - Number(getPlayerOverall(a) || 0)).slice(0, 2)
          .map((p) => `${getPlayerName(p)}'s camp says a decision is coming${p.competing_clubs > 1 ? `; ${p.competing_clubs} clubs are still in it` : ""}.`);
        const team = franchiseState?.team || {};
        if (userSigned.length || userLost.length || userRejected.length || stillOut.length || big.length) {
          setNight({ day: result?.day || result?.free_agency_market?.fa_market_day, phaseLabel: result?.free_agency_market?.market_phase_label,
            userSigned, userLost, userRejected, stillOut, big, rumours, myAbbr: team.abbreviation || team.abbrev || "", myName: team.name || "" });
        }
      }
      const names = [
        ...userSigned.map((s) => s.name || s.player_id),
        ...cpuSigned.map((s) => s.name || s.player_id),
      ]
        .filter(Boolean)
        .slice(0, 4);
      setFeedback(
        `Day ${result?.day || result?.free_agency_market?.fa_market_day || "—"} · ${
          result?.free_agency_market?.market_phase_label || ""
        }${names.length ? ` · ${names.join(", ")}` : " · Market moved"}`
      );
      if (days > 1 && userLost.length) {
        const first = userLost[0];
        setDealPopup({
          tone: "deny",
          kicker: "Free agency",
          title: "Signed elsewhere",
          player: first.name || first.player_id,
          body: `${first.name || "He"} took ${first.signed_team_name || "another club"}'s offer instead of yours${
            first.your_aav_m != null ? ` (you offered ${formatMoney(first.your_aav_m)} × ${first.your_years}y)` : ""
          }.${userLost.length > 1 ? ` ${userLost.length - 1} more of your targets also signed elsewhere.` : ""}`,
          terms:
            first.aav_m != null ? `${first.signed_team_abbrev || ""} · ${formatMoney(first.aav_m)} × ${first.years}y` : null,
          cta: "Close",
        });
      } else if (days > 1 && userSigned.length) {
        const first = userSigned[0];
        setDealPopup({
          tone: "accept",
          kicker: "Free agency",
          title: "Deal accepted",
          player: first.name || first.player_id,
          body: `${first.name || "Player"} accepted your pending offer.`,
          terms:
            first.aav_m != null && first.years != null
              ? `${formatMoney(first.aav_m)} × ${first.years}y`
              : null,
          cta: "Continue",
        });
      } else if (days > 1 && userRejected.length) {
        const first = userRejected[0];
        setDealPopup({
          tone: "deny",
          kicker: "Free agency",
          title: "Deal declined",
          player: first.name || first.player_id,
          body:
            first.feedback ||
            first.reason ||
            `${first.name || "Player"} declined your pending offer.`,
          cta: "Close",
        });
      }
      if (selectedId) {
        const stillThere = safeArray(result?.free_agency_market?.free_agents).some(
          (p) => String(p.player_id || p.id) === String(selectedId)
        );
        if (!stillThere) setSelectedId(null);
      }
    } catch (e) {
      setError(e?.message || "Could not advance market day");
    } finally {
      setBusy(false);
    }
  };

  const jumpToSeason = async () => {
    if (busy) return;
    setBusy(true);
    setError("");
    try {
      const result = await simFreeAgencyToSeasonStart();
      if (result?.state) mergeFranchiseState(result.state);
      // The sim stops at training camp; keep the event layer open so camp shows.
      const stage = String(result?.state?.offseason_stage || result?.offseason_stage || "").toLowerCase();
      setFranchiseEventForceOpen(stage === "next_season_reveal");
    } catch (e) {
      const detail = e?.response?.data?.detail;
      setError(typeof detail === "string" ? detail : e?.message || "Could not open the season");
    } finally {
      setBusy(false);
    }
  };

  const submitSign = async () => {
    if (!selected || busy) return;
    setBusy(true);
    setError("");
    setFeedback("");
    try {
      const pid = selected.player_id || selected.id;
      const result = await signFreeAgent({
        player_id: pid,
        aav_m: offerAavNum,
        years: offerYearsNum,
        ntc: offerNtcMode === "FULL" || offerNtcMode === "MODIFIED",
        ntc_mode: offerNtcMode,
        m_ntc: offerNtcMode === "MODIFIED",
        nmc: offerNmc,
        signing_bonus_m: offerBonusNum,
        contract_category: contractCategory,
        two_way: contractCategory === "nhl_two_way",
        nhl_roster: nhlRoster,
        nhl_only: nhlRoster,
        context: "ufa",
      });
      setResponse(result);
      {
        const pr = result?.player_response || {};
        const co = result?.evaluation?.counter_offer || {};
        const cAav = pr.counter_cap_hit ?? co.aav_m ?? co.cap_hit_m;
        const cYrs = pr.counter_term ?? co.years;
        setFaChat((prev) => [
          ...prev,
          { who: "you", name: "You", text: offerLine({ aav: offerAavNum, years: offerYearsNum, clause: offerNmc ? "NMC" : offerNtc ? (offerNtcModified ? "modified no-trade" : "no-trade clause") : "", bonus: offerBonusNum }) },
          {
            who: "agent",
            name: deskPlayer?.agent?.name || "His agent",
            text: replyLine(result, {
              counter: cAav != null && cYrs != null ? { aav_m: Number(cAav), years: Number(cYrs), nmc: Boolean(pr.counter_nmc ?? co.nmc), ntc_mode: String(pr.ntc_mode || co.ntc_mode || "").toUpperCase() } : null,
              fallback: "We'll weigh it against the others and call you back.",
            }),
          },
        ].slice(-24));
      }
      applyMarketPayload(result);
      const popup = buildDealOutcome(result, {
        playerName: getPlayerName(selected),
        contextLabel: "Free agency",
      });
      if (popup) setDealPopup(popup);
      if (result?.ok && result?.status === "accepted") {
        setFeedback(`Signed ${getPlayerName(selected)}`);
        setRows((prev) => prev.filter((p) => String(p.player_id || p.id) !== String(pid)));
        setSelectedId(null);
      } else if (result?.status === "pending") {
        setFeedback(
          result?.player_response?.feedback ||
            "Offer pending — player is evaluating. Hit Sim Day to hear back."
        );
        if (!popup) {
          setDealPopup({
            tone: "pending",
            kicker: "Free agency",
            title: "Offer pending",
            player: getPlayerName(selected),
            body:
              result?.player_response?.feedback ||
              "Player is evaluating your offer. Sim Day to hear back.",
            terms: `${formatMoney(offerAavNum)} × ${offerYearsNum}y`,
            cta: "Got it",
          });
        }
        setRows((prev) =>
          prev.map((p) =>
            String(p.player_id || p.id) === String(pid)
              ? {
                  ...p,
                  decision_state: "evaluating_offers",
                  decision_reason: "Evaluating your offer",
                }
              : p
          )
        );
      } else if (result?.status === "countered" || result?.status === "rejected") {
        setFeedback(result?.player_response?.feedback || "Player countered");
      } else if (!result?.ok) {
        setError(result?.reason || result?.user_message || "Signing failed");
        if (!popup) {
          setDealPopup({
            tone: "deny",
            kicker: "Free agency",
            title: "Deal declined",
            player: getPlayerName(selected),
            body: result?.reason || result?.user_message || "Signing failed",
            cta: "Close",
          });
        }
      }
    } catch (e) {
      setError(e?.message || "Signing failed");
    } finally {
      setBusy(false);
    }
  };

  const submitSheet = async () => {
    if (!selected || busy) return;
    setBusy(true);
    setError("");
    setFeedback("");
    try {
      const pid = selected.player_id || selected.id;
      const result = await submitOfferSheet({
        player_id: pid,
        rights_team_id: selected.rights_team_id,
        aav_m: offerAavNum,
        years: offerYearsNum,
        signing_bonus_m: offerBonusNum,
      });
      if (result?.ok) {
        const comp =
          result?.offer_sheet?.compensation_label || offerSheetCompensation(offerSheetInfo.tiers, offerCapHitNum);
        setDealPopup({
          tone: "pending",
          kicker: "Offer sheet",
          title: "Offer sheet tendered",
          player: getPlayerName(selected),
          body: `${selected.rights_team_name || selected.rights_team_abbrev || "His club"} has ${
            result?.offer_sheet?.match_deadline_days ?? 7
          } days to match. If they decline, he signs with you and you owe: ${comp}.`,
          terms: `${formatMoney(offerAavNum)} × ${offerYearsNum}y`,
          cta: "Got it",
        });
        setMarket((prev) => ({
          ...prev,
          offer_sheets: {
            ...(prev.offer_sheets || {}),
            targets: safeArray(prev.offer_sheets?.targets).map((t) =>
              String(t.player_id || t.id) === String(pid)
                ? { ...t, offer_sheet_pending: true, offer_sheet_by_user: true }
                : t
            ),
          },
        }));
        setFeedback(`Offer sheet tendered to ${getPlayerName(selected)} — Sim Day for the match decision.`);
      } else {
        setError(result?.reason || "Offer sheet rejected");
      }
    } catch (e) {
      setError(e?.message || "Offer sheet failed");
    } finally {
      setBusy(false);
    }
  };

  const toggleWatch = (id) => {
    setWatch((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      try {
        window.localStorage.setItem(watchKey, JSON.stringify([...next]));
      } catch (e) {
        // storage off: the watchlist lives for this visit only
      }
      return next;
    });
  };

  const seasonStats =
    deskPlayer?.stats_central?.season_stats ||
    deskPlayer?.season_stats ||
    deskPlayer?.previous_season_stats ||
    {};
  const sc = deskPlayer?.stats_central || {};
  const percentiles = safeArray(sc.percentiles);
  const previousTeams = safeArray(deskPlayer?.previous_teams);
  const competing = safeArray(selected?.competing_offers);
  const interested = safeArray(selected?.interested_teams);
  const slotUsed =
    slots.used != null
      ? slots.used
      : slots.limit != null && slots.open != null
        ? slots.limit - slots.open
        : null;

  const fmtPctile = (n) => (n == null || !Number.isFinite(Number(n)) ? "—" : `${Math.round(Number(n))}th`);
  const fmtWar = (n) => (n == null || !Number.isFinite(Number(n)) ? "—" : Number(n).toFixed(2));
  const fmtStat = (n, digits = 0) => {
    if (n == null || n === "") return "—";
    const v = Number(n);
    if (!Number.isFinite(v)) return String(n);
    return digits ? v.toFixed(digits) : String(Math.round(v));
  };

  return (
    <>
    <FaDecisionNight night={night} onClose={() => setNight(null)} />
    <DealOutcomeModal prefix={prefix} deal={dealPopup} onClose={() => setDealPopup(null)} />
    <CinematicEventShell
      prefix={prefix}
      phaseLabel="FREE AGENCY WIRE"
      phaseStyle="text"
      titleVariant="market"
      rootClassName={`${prefix}-root--market edraft-skin`}
      seasonLabel={seasonLabel(franchiseState)}
      title="Market Board"
      hideTitle
      hideEyebrow
      hideTicker
      ctaLabel={ctaLabel}
      onContinue={continueHandler}
      secondaryCtaLabel={
        inOffseasonWire && typeof onReopenStage === "function" ? "NHL Re-Sign" : ""
      }
      onSecondaryCta={
        inOffseasonWire && typeof onReopenStage === "function"
          ? () => onReopenStage("re_sign")
          : undefined
      }
      onBack={onBack}
      footerAlign="split"
      railTitle={null}
      railHint={null}
      heroContent={
        <div className={`${prefix}-workspace`}>
          <FaWire signings={dayReport && safeArray(dayReport.signings).length ? dayReport.signings : recent} day={dayReport?.day ?? market.fa_market_day} />
          <div className={`${prefix}-fa-bar`}>
            <div className={`${prefix}-fa-phase`}>
              <h2>{market.market_phase_label || "Open market"}</h2>
              <p>
                Day {market.fa_market_day ?? 0} · {market.available_count ?? rows.length} available
              </p>
            </div>
            <div className={`${prefix}-fa-cap`}>
              <strong>{formatMoney(capSpace)}</strong>
              <span>
                cap space · {slotUsed != null && slots.limit != null ? `${slotUsed}/${slots.limit}` : `${slots.open ?? "—"} open`} contracts
                {bonusAllowed ? " · bonuses allowed" : ""}
              </span>
            </div>
            <div className={`${prefix}-fa-sim`}>
              <button type="button" className={`${prefix}-sim-btn is-primary`} disabled={busy} onClick={() => advanceDay(1)}>
                {busy ? "Simming…" : "Sim a day"}
              </button>
              <button type="button" className={`${prefix}-sim-btn`} disabled={busy} onClick={() => advanceDay(7)}>
                Sim a week
              </button>
              <button type="button" className={`${prefix}-sim-btn`} disabled={busy} onClick={jumpToSeason}>
                Sim to training camp
              </button>
            </div>
          </div>
          <FaOfferBoard rows={rows} selectedId={selectedId} onPick={(id) => setSelectedId(id)} />
          <FaFrenzyStrip rows={rows} selectedId={selectedId} onPick={(id) => setSelectedId(id)} />
          {market.cap_release?.text ? (
            <details className={`${prefix}-fa-notice`}>
              <summary>{String(market.cap_release.text).split(":")[0]}</summary>
              <p>{market.cap_release.text}</p>
            </details>
          ) : null}

          <div className={`${prefix}-fa-tools`}>
            <input
              className={`${prefix}-fa-search`}
              type="search"
              aria-label="Search free agents"
              placeholder="Search name, team, country"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
            />
            <div className={`${prefix}-fa-filters`} role="tablist" aria-label="Filter free agents">
              {[
                ["all", "All"],
                ["F", "Forwards"],
                ["D", "Defense"],
                ["G", "Goalies"],
                null,
                ["elite", "Elite"],
                ["top6", "Top 6"],
                ["young", "Young"],
                ["vet", "Veterans"],
                ["cheap", "Cheap"],
                null,
                ["ufa", "UFAs"],
                ["overseas", `✈ Overseas ${rows.filter((r) => overseasLeague(r)).length}`],
                ["offersheet", `Offer-sheet RFAs ${sheetTargets.length}`],
                ["myrfa", `My RFAs ${ownRfas.length}`],
                ["hot", "Bidding wars"],
                ["watch", "Watchlist"],
              ].map((item, i) =>
                item ? (
                  <button
                    key={item[0]}
                    type="button"
                    role="tab"
                    aria-selected={filter === item[0]}
                    className={`${prefix}-fa-chip${filter === item[0] ? " is-active" : ""}`}
                    onClick={() => setFilter(item[0])}
                  >
                    {item[1]}
                  </button>
                ) : (
                  <i key={`sep-${i}`} className={`${prefix}-fa-sep`} aria-hidden="true" />
                )
              )}
            </div>
            <select
              className={`${prefix}-fa-sort`}
              aria-label="Sort free agents"
              value={sortKey}
              onChange={(e) => setSortKey(e.target.value)}
            >
              <option value="overall">Sort by OVR</option>
              <option value="potential">Sort by potential</option>
              <option value="attr">{faAttr ? `Sort by ${attrLabel(faAttr).toLowerCase()}` : "Sort by physicality"}</option>
              <option value="height">Sort by height</option>
              <option value="ask">Sort by ask</option>
              <option value="age">Sort by age</option>
              <option value="interest">Sort by interest in you</option>
            </select>
            <div className={`${prefix}-fa-attr`} role="group" aria-label="Search by attribute">
              <select
                className={`${prefix}-fa-sort`}
                aria-label="Attribute"
                value={faAttr}
                onChange={(e) => {
                  const next = e.target.value;
                  setFaAttr(next);
                  if (next) setSortKey("attr");
                  else if (sortKey === "attr") setSortKey("overall");
                }}
              >
                {ATTR_SEARCH_OPTIONS.map((o) => (
                  <option key={o.value || "any"} value={o.value}>{o.label}</option>
                ))}
              </select>
              {faAttr ? (
                <label className={`${prefix}-fa-attr-min`}>
                  <span>{attrLabel(faAttr)} ≥</span>
                  <input
                    type="number"
                    inputMode="numeric"
                    min="0"
                    max={faAttr === "ht" ? 215 : faAttr === "wt" ? 130 : 99}
                    value={faAttrMin}
                    placeholder={faAttr === "ht" ? "190" : faAttr === "wt" ? "95" : "80"}
                    onChange={(e) => setFaAttrMin(e.target.value)}
                  />
                </label>
              ) : null}
            </div>
          </div>

          {error ? <p className={`${prefix}-warn`}>{error}</p> : null}
          {feedback ? <p className={`${prefix}-context`}>{feedback}</p> : null}
          {dossierId ? (
            <React.Suspense fallback={null}>
              <AnyPlayerDossierLazy
                playerId={dossierId}
                seed={rows.find((r) => String(r.player_id || r.id) === String(dossierId)) || null}
                franchiseState={franchiseState}
                onClose={() => setDossierId("")}
              />
            </React.Suspense>
          ) : null}

          <div className={`${prefix}-fa-layout`}>
            <div className={`${prefix}-fa-list`} onScroll={onFaListScroll}>
              <p className={`${prefix}-fa-count`}>{filtered.length} free agents{filtered.length > faVisible ? ` · showing ${faVisible}` : ""}</p>
              {filtered.length ? (
                faListRows
              ) : (
                <p className={`${prefix}-empty`}>
                  {market.empty_reason || "No free agents match"}
                </p>
              )}
              {filtered.length > faVisible ? (
                <button type="button" className={`${prefix}-fa-more`} onClick={() => setFaVisible((v) => v + FA_PAGE)}>
                  Show {Math.min(FA_PAGE, filtered.length - faVisible)} more
                </button>
              ) : null}
            </div>

            <aside className={`${prefix}-fa-desk`}>
              {!selected ? (
                <p className={`${prefix}-empty`}>
                  {filter === "offersheet"
                    ? sheetTargets.length
                      ? "Select an RFA to draft an offer sheet."
                      : "No unsigned RFAs right now. Clubs qualify their RFAs on Opening Day and settle them within the first week."
                    : filter === "myrfa"
                      ? ownRfas.length
                        ? "Select one of your RFAs."
                        : "You hold no RFA rights right now."
                      : "Select a free agent to open the signing desk."}
                </p>
              ) : selected._ownRfa ? (
                <div className="fa-own-rfa">
                  <span className="fa-own-rfa__kicker">Your RFA</span>
                  <h3>{getPlayerName(selected)}</h3>
                  <p>
                    {[getPlayerPosition(selected), selected.age != null ? `Age ${selected.age}` : null, selected.overall != null ? `${Math.round(selected.overall)} OVR` : null]
                      .filter(Boolean)
                      .join(" · ")}
                  </p>
                  <dl>
                    <div><dt>Status</dt><dd>{selected.qualified ? "Qualified · rights held" : "Not qualified"}</dd></div>
                    <div><dt>Qualifying offer</dt><dd>{formatMoney(selected.tender_aav_m ?? selected.qualifying_offer_aav_m)}</dd></div>
                    <div><dt>Last salary</dt><dd>{formatMoney(selected.previous_aav_m)}</dd></div>
                  </dl>
                  <p className="fa-own-rfa__note">
                    {selected.qualified
                      ? "His rights are yours. Negotiate a deal from Contracts, go to arbitration, or match any offer sheet. Unsigned by the season, he settles at his ask."
                      : "Qualify him to keep his rights. If you don't by July 1, he walks as an unrestricted free agent."}
                  </p>
                  {!selected.qualified ? (
                    <button type="button" className="nd-btn nd-btn--primary nd2-primary nd2-pick__go" disabled={ownRfaBusy} onClick={() => qualifyOwnRfa(selected)}>
                      {ownRfaBusy ? "…" : `Qualify · ${formatMoney(selected.qualifying_offer_aav_m)}`}
                    </button>
                  ) : null}
                  {ownRfaNote ? <p className="fa-own-rfa__note">{ownRfaNote}</p> : null}
                </div>
              ) : (
                <>
                <div className="nd2-pick">
                  <div className="nd2-pick__face">
                    <PlayerHeadshot
                      player={ensurePlayerHeadshotFields({
                        ...deskPlayer,
                        id: deskPlayer.player_id || deskPlayer.id,
                        player_id: deskPlayer.player_id || deskPlayer.id,
                        name: getPlayerName(deskPlayer),
                        position: getPlayerPosition(deskPlayer),
                        age: deskPlayer.age,
                        nationality: deskPlayer.nationality,
                      })}
                      size="md"
                      showFlag={false}
                    />
                  </div>
                  <h3>
                    {getPlayerName(deskPlayer)} <RightsBadge prefix={prefix} row={deskPlayer} />
                    <button type="button" className={`${prefix}-fa-file is-desk`} onClick={() => setDossierId(String(deskPlayer.player_id || deskPlayer.id || ""))}>
                      Player file
                    </button>
                  </h3>
                  <p>
                    {[
                      getPlayerPosition(deskPlayer),
                      getPlayerOverall(deskPlayer) != null ? `${getPlayerOverall(deskPlayer)} OVR` : null,
                      deskPlayer.age != null ? `age ${deskPlayer.age}` : null,
                      deskPlayer.role,
                    ].filter(Boolean).join(" · ")}
                  </p>
                  <dl className="nd2-pick__facts">
                    <div>
                      <dt>{isOfferSheet ? "Market value" : "Asking"}</dt>
                      <dd>{formatMoney(isOfferSheet ? selected.market_value_m : deskPlayer.askingAav ?? deskPlayer.ask_aav_m)}</dd>
                    </div>
                    <div>
                      <dt>Term</dt>
                      <dd>{deskPlayer.askingTerm ?? deskPlayer.asking_term ?? "—"} yrs</dd>
                    </div>
                    <div>
                      <dt>Interest in you</dt>
                      <dd className={interestTone(selected.interest_to_user)}>
                        {selected.interest_to_user != null ? `${Math.round(Number(selected.interest_to_user))} · ${selected.interest_to_user_label || ""}` : "—"}
                      </dd>
                    </div>
                    <div>
                      <dt>Fit with you</dt>
                      <dd>{selected.destination_fit?.label || "—"}</dd>
                    </div>
                    <div>
                      <dt>Offers in</dt>
                      <dd>{competing.length}</dd>
                    </div>
                  </dl>
                  {safeArray(selected.interest_factors).length ? (
                    <div className="fad-why" aria-label="Why he would or wouldn't come">
                      {safeArray(selected.interest_factors).slice(0, 4).map((f) => (
                        <span key={f.key + f.label} className={Number(f.effect) >= 0 ? "is-good" : "is-bad"}>
                          <b>{Number(f.effect) >= 0 ? "+" : "−"}{Math.abs(Number(f.effect) || 0).toFixed(1)}</b>{f.label}
                        </span>
                      ))}
                    </div>
                  ) : null}
                  {!isOfferSheet ? (
                    <div className={`fad-mood is-${selected.decision_mood || "waiting"}`}>
                      <span>{FA_MOOD[selected.decision_mood || "waiting"]}</span>
                      <i title="Urgency against patience: full means he signs any day"><s style={{ width: `${Math.round((Number(selected.decision_meter) || 0) * 100)}%` }} /></i>
                      {selected.your_offer_answer_in != null ? <em>Answers you in ~{selected.your_offer_answer_in} day{selected.your_offer_answer_in === 1 ? "" : "s"}</em> : null}
                    </div>
                  ) : null}
                  {competing.length ? (
                    <div className="fad-board" aria-label="Offers, ranked the way he ranks them">
                      <span className="fad-board__label">Ranked the way <b>he</b> ranks them: money × term × fit</span>
                      {competing.slice(0, 5).map((o, i) => (
                        <div key={`${o.team_id}-${o.aav_m}`} className={`fad-board__row${o.is_user ? " is-you" : ""}${i === 0 ? " is-lead" : ""}`}>
                          <span className="fad-board__rank">{i === 0 ? "👑" : i + 1}</span>
                          <TeamLogoBadge
                            teamLogo={resolveFranchiseTeamLogo({ abbrev: o.team_abbrev, team_abbrev: o.team_abbrev, name: o.team_name }, o.team_name || o.team_abbrev)}
                            teamName={o.team_name || o.team_abbrev}
                            size={22}
                            variant="circle"
                          />
                          <strong>{o.is_user ? "You" : o.team_abbrev}</strong>
                          <i><s style={{ width: `${Math.max(6, Number(o.value_pct) || 0)}%` }} /></i>
                          <em>{formatMoney(o.aav_m)} × {o.years}</em>
                        </div>
                      ))}
                      {selected.your_offer_rank && !selected.your_offer_leads && selected.match_aav_m ? (
                        <p className="fad-board__tip">To lead at the same term, offer about <b>{formatMoney(selected.match_aav_m)}</b>, or win on fit and term.</p>
                      ) : null}
                    </div>
                  ) : null}
                  <button type="button" className="nd-btn nd-btn--primary nd2-primary nd2-pick__go" onClick={() => setFaRoom(true)}>
                    {isOfferSheet ? "Draft the offer sheet" : "Open negotiation"}
                  </button>
                  <p className="nd2-note">Opens the negotiation room: your offer, the agent's replies and his file side by side. Double-click a name to jump straight in.</p>
                </div>
                <NegotiationRoom
                  open={faRoom}
                  kicker={isOfferSheet ? "Offer sheet" : `Free agency${dayReport?.day ? ` · day ${dayReport.day}` : ""}`}
                  title={`${isOfferSheet ? "Offer sheet" : "Contract talks"} · ${getPlayerName(deskPlayer)}`}
                  onClose={() => !busy && setFaRoom(false)}
                >
                <div className="nd nd3 nd3--fa">
                  <header className="nd3-top">
                    <span aria-hidden="true" />
                    <div className="nd3-face">
                      <PlayerHeadshot
                        player={ensurePlayerHeadshotFields({
                          ...deskPlayer,
                          id: deskPlayer.player_id || deskPlayer.id,
                          player_id: deskPlayer.player_id || deskPlayer.id,
                          name: getPlayerName(deskPlayer),
                          position: getPlayerPosition(deskPlayer),
                          age: deskPlayer.age,
                          nationality: deskPlayer.nationality,
                        })}
                        size="md"
                        showFlag={false}
                      />
                    </div>
                    <div className="nd3-who">
                      <h3>{getPlayerName(deskPlayer)} <RightsBadge prefix={prefix} row={deskPlayer} /></h3>
                      <p>
                        {[
                          getPlayerPosition(deskPlayer),
                          getPlayerOverall(deskPlayer) != null ? `${getPlayerOverall(deskPlayer)} OVR` : null,
                          deskPlayer.age != null ? `Age ${deskPlayer.age}` : null,
                          deskPlayer.potential != null ? `Potential ${deskPlayer.potential}` : null,
                          deskPlayer.role,
                        ].filter(Boolean).join(" · ")}
                      </p>
                    </div>
                    <div className="nd3-chips">
                      <span className="nd3-chip">
                        <em>{isOfferSheet ? "Rights" : "Last with"}</em>
                        {deskPlayer.rights_team_name || deskPlayer.previous_team || deskPlayer.current_team || deskPlayer.nhl_team || "No club"}
                      </span>
                      {selected.interest_to_user_label ? (
                        <span className="nd3-chip"><em>Interest in you</em>{selected.interest_to_user_label}</span>
                      ) : null}
                      {deskPlayer?.agent?.name ? (
                        <span className="nd3-chip"><em>Agent</em>{deskPlayer.agent.name}</span>
                      ) : null}
                    </div>
                  </header>

                  {(() => {
                    const ev = response?.evaluation || {};
                    const want = Number(ev.team_ask_aav_m ?? ev.want_aav_m ?? deskPlayer.askingAav ?? deskPlayer.ask_aav_m);
                    const wantYrs = ev.want_years ?? deskPlayer.askingTerm ?? deskPlayer.asking_term;
                    const wantClause = ev.preferred_clause || deskPlayer.wants_clause;
                    const gap = Number.isFinite(want) ? offerAavNum - want : NaN;
                    const tone = negoInterest >= 88 ? "instant" : negoWillAccept ? "good" : negoInterest >= 40 ? "mid" : "bad";
                    return (
                      <section className={`nd3-board tone-${tone}${!isOfferSheet && negoWillAccept ? " will-accept" : ""}`} aria-label="Where the deal stands">
                        <div className="nd3-side-card is-them">
                          {isOfferSheet ? (
                            <>
                              <span>If unmatched</span>
                              <strong>{offerSheetCompensation(offerSheetInfo.tiers, offerCapHitNum)}</strong>
                              <em>market {formatMoney(selected.market_value_m)}</em>
                            </>
                          ) : (
                            <>
                              <span>They want</span>
                              <strong>{Number.isFinite(want) ? formatMoney(want) : "—"}</strong>
                              <em>{wantYrs ?? "—"} yrs{wantClause && wantClause !== "None" ? ` · ${wantClause}` : ""}</em>
                            </>
                          )}
                        </div>
                        {isOfferSheet ? (
                          <div className="nd3-meter">
                            <div className="nd3-meter__top">
                              <b className="nd3-meter__num">⇄</b>
                              <span className="nd3-meter__status">
                                {selected.rights_team_name || selected.rights_team_abbrev || "His club"} can match. Clubs usually match offers near market value.
                              </span>
                            </div>
                            <small>
                              Previous AAV {formatMoney(selected.previous_aav_m)}
                              {selected.offer_sheet_pending
                                ? selected.offer_sheet_by_user
                                  ? " · Your offer sheet is already on the table."
                                  : " · Another club already has an offer sheet pending."
                                : ""}
                            </small>
                          </div>
                        ) : (
                          <div className="nd3-meter">
                            <div className="nd3-meter__top">
                              <b className="nd3-meter__num">{negoInterest ? Math.round(negoInterest) : "—"}</b>
                              <span className="nd3-meter__status">
                                {negoWillAccept ? "He'd sign this" : `Needs ${Math.round(negoAcceptCut)} to sign`}
                              </span>
                              {negoTalks && negoTalks.rounds_left != null ? (
                                <em className="nd3-rounds" title="Rejected offers left before he ends talks">
                                  {Array.from({ length: 6 }, (_, i) => <i key={i} className={i < negoTalks.rounds_left ? "is-on" : ""} />)}
                                </em>
                              ) : null}
                            </div>
                            <div className="nd3-meter__track">
                              <i className="nd3-meter__fill" style={{ width: `${Math.max(4, Math.min(100, negoInterest || 4))}%` }} />
                              <i className="nd3-meter__mark" style={{ left: `${negoAcceptCut}%` }} title="Accept line" />
                            </div>
                            <small>
                              {Number.isFinite(gap) ? (
                                <span className={`nd3-gap ${Math.abs(gap) < 0.005 ? "is-even" : gap > 0 ? "is-up" : "is-down"}`}>
                                  {Math.abs(gap) < 0.005 ? "Right at his ask" : `${formatMoney(Math.abs(gap))} ${gap > 0 ? "over" : "under"} his ask`}
                                </span>
                              ) : null}
                              {negoFeedback ? ` · ${negoFeedback}` : selected.sign_likelihood != null ? ` · ${Math.round(Number(selected.sign_likelihood) * 100)}% likely to sign somewhere this window` : ""}
                            </small>
                          </div>
                        )}
                        <div className="nd3-side-card is-you">
                          <span>You offer</span>
                          <strong>{formatMoney(offerAavNum)}</strong>
                          <em>{offerYearsNum} yrs{offerNmc ? " · NMC" : offerNtc ? (offerNtcModified ? " · M-NTC" : " · NTC") : ""}</em>
                        </div>
                      </section>
                    );
                  })()}

                  <div className="nd3-main">
                    <section className="nd3-terms" aria-label="Your offer">
                      {(() => {
                        const ev = response?.evaluation || {};
                        const want = Number(ev.team_ask_aav_m ?? ev.want_aav_m ?? deskPlayer.askingAav ?? deskPlayer.ask_aav_m);
                        const sliderMax = Math.min(Number(bonus.max_salary_m || 99), Math.max(12, offerAavNum * 1.35, Number(selected.ask_aav_m || selected.askingAav || 4) * 1.4));
                        const clamp = (v) => Math.min(sliderMax, Math.max(minSalaryM, v));
                        const setAav = (v) => { faTouchedRef.current = true; setOfferAav(clamp(Math.round(v * 40) / 40).toFixed(3)); };
                        const askPct = Number.isFinite(want) && sliderMax > minSalaryM ? ((want - minSalaryM) / (sliderMax - minSalaryM)) * 100 : null;
                        const wantYrs = Number(ev.want_years ?? deskPlayer.askingTerm ?? deskPlayer.asking_term);
                        const wantClause = String(ev.preferred_clause || deskPlayer.wants_clause || "None");
                        return (
                          <div className="nd3-field">
                            <div className="nd3-field__head">
                              <span>Cap hit per year</span>
                              <div className="nd3-quick" role="group" aria-label="Quick adjust">
                                <button type="button" disabled={busy} onClick={() => setAav(offerAavNum * 0.95)}>−5%</button>
                                {Number.isFinite(want) && !isOfferSheet ? (
                                  <button
                                    type="button"
                                    className="is-match"
                                    disabled={busy}
                                    onClick={() => {
                                      setAav(want);
                                      if (Number.isFinite(wantYrs) && wantYrs > 0) setOfferYears(String(Math.round(wantYrs)));
                                      const w = wantClause.toUpperCase();
                                      setOfferNmc(w === "NMC");
                                      setOfferNtc(w === "NTC" || w === "M-NTC" || w === "NMC");
                                      setOfferNtcModified(w === "M-NTC");
                                    }}
                                  >
                                    Match ask
                                  </button>
                                ) : null}
                                <button type="button" disabled={busy} onClick={() => setAav(offerAavNum * 1.05)}>+5%</button>
                              </div>
                            </div>
                            <div className="nd-range nd3-range">
                              <input
                                type="range"
                                aria-label="Offer cap hit"
                                min={minSalaryM}
                                max={sliderMax}
                                step="0.025"
                                value={clamp(offerAavNum || minSalaryM)}
                                disabled={busy}
                                onChange={(e) => { faTouchedRef.current = true; setOfferAav(Number(e.target.value).toFixed(3)); }}
                              />
                              {askPct != null && askPct >= 0 && askPct <= 100 ? <i className="nd-range__ask" style={{ left: `${askPct}%` }} title={`His ask ${formatMoney(want)}`} /> : null}
                            </div>
                            <div className="nd3-scale">
                              <span>{formatMoney(minSalaryM)}</span>
                              <span>▲ = his ask</span>
                              <span>{formatMoney(sliderMax)}</span>
                            </div>
                            {Number(ev.team_ask_aav_m) > Number(ev.want_aav_m) + 0.01 ? (
                              <p className="nd2-teamprice">
                                Asks {formatMoney(ev.want_aav_m)} around the league · <b>{formatMoney(ev.team_ask_aav_m)} to sign here</b>
                                {ev.team_premium_reason ? <em> ({ev.team_premium_reason})</em> : null}
                              </p>
                            ) : null}
                          </div>
                        );
                      })()}
                      <div className="nd3-field nd3-field--row">
                        <span>Years</span>
                        <div className="nd-seg" role="group" aria-label="Contract years">
                          {termOptionsUfa.map((y) => (
                            <button
                              key={y}
                              type="button"
                              className={`${offerYearsNum === y ? "is-active" : ""}${Number(response?.evaluation?.want_years ?? deskPlayer.askingTerm) === y ? " is-want" : ""}`}
                              aria-pressed={offerYearsNum === y}
                              disabled={busy}
                              onClick={() => { faTouchedRef.current = true; setOfferYears(String(y)); }}
                            >
                              {y}
                            </button>
                          ))}
                        </div>
                      </div>
                      {isOfferSheet ? null : (
                        <div className="nd3-field nd3-field--row">
                          <span>Protection</span>
                          <div className="nd-seg" role="group" aria-label="Contract clauses">
                            {[
                              ["none", "None", !offerNtc && !offerNmc],
                              ["ntc", "NTC", offerNtc && !offerNtcModified && !offerNmc],
                              ["mntc", "M-NTC", offerNtc && offerNtcModified && !offerNmc],
                              ["nmc", "NMC", offerNmc],
                            ].map(([id, label, on]) => (
                              <button
                                key={id}
                                type="button"
                                className={on ? "is-active" : ""}
                                aria-pressed={on}
                                disabled={busy}
                                onClick={() => {
                                  faTouchedRef.current = true;
                                  setOfferNmc(id === "nmc");
                                  setOfferNtc(id === "ntc" || id === "mntc" || id === "nmc");
                                  setOfferNtcModified(id === "mntc");
                                }}
                              >
                                {label}
                                {label !== "None" && String(response?.evaluation?.preferred_clause || deskPlayer.wants_clause || "") === label ? <em>wants</em> : null}
                              </button>
                            ))}
                          </div>
                        </div>
                      )}
                      <details className="nd3-more" open={contractCategory !== "nhl_one_way" || offerBonusNum > 0 || nhlRoster || undefined}>
                        <summary>
                          More terms
                          <small>
                            {[
                              isOfferSheet ? null : (contractCategory === "nhl_one_way" ? "One-way" : contractCategory === "nhl_two_way" ? "Two-way" : contractCategory === "ahl" ? "AHL" : "PTO"),
                              bonusAllowed ? (offerBonusNum > 0 ? `${formatMoney(offerBonusNum)} bonus` : "Signing bonus") : null,
                              !isOfferSheet && offerAavNum <= 1.15 ? "NHL roster" : null,
                            ].filter(Boolean).join(" · ") || "Signing bonus"}
                          </small>
                        </summary>
                        {isOfferSheet ? null : (
                          <div className="nd3-field nd3-field--row">
                            <span>Contract</span>
                            <div className="nd-seg" role="group" aria-label="Contract type">
                              {[
                                ["nhl_one_way", "One-way"],
                                ["nhl_two_way", "Two-way"],
                                ["ahl", "AHL"],
                                ["pto", "PTO"],
                              ].map(([id, label]) => (
                                <button
                                  key={id}
                                  type="button"
                                  className={contractCategory === id ? "is-active" : ""}
                                  aria-pressed={contractCategory === id}
                                  disabled={busy}
                                  onClick={() => setContractCategory(id)}
                                >
                                  {label}
                                </button>
                              ))}
                            </div>
                          </div>
                        )}
                        {isOfferSheet || offerAavNum > 1.15 ? null : (
                          <label className="nd3-check">
                            <input type="checkbox" checked={nhlRoster} disabled={busy} onChange={(e) => setNhlRoster(e.target.checked)} />
                            <span>
                              <b>Keep him up.</b> Off: a deal at $1.15M or less reports to the AHL. Waiver-exempt and two-way deals go straight down; anyone else has to clear waivers. The hit is $0 once he's down.
                            </span>
                          </label>
                        )}
                        <div className="nd3-field">
                          <div className="nd3-field__head">
                            <span>Signing bonus</span>
                            <strong>{bonusAllowed ? formatMoney(offerBonusNum) : "Not available"}</strong>
                          </div>
                          {bonusAllowed ? (
                            <div className="nd-range">
                              <input
                                type="range"
                                aria-label="Signing bonus"
                                min={0}
                                max={bonusCapM}
                                step="0.025"
                                value={offerBonusNum}
                                disabled={busy}
                                onChange={(e) => { faTouchedRef.current = true; setOfferBonus(Number(e.target.value).toFixed(3)); }}
                              />
                            </div>
                          ) : (
                            <p className="nd3-note">
                              {bonus.label || `Signing bonuses need club revenue of $${Math.round(Number(bonus.floor_m) || 155)}M or more.`}
                            </p>
                          )}
                        </div>
                      </details>
                      {isOfferSheet ? null : (
                        <NegoDealChecklist
                          evaluation={response?.evaluation}
                          desk={deskPlayer}
                          offerAav={offerAavNum}
                          offerYears={offerYears}
                          clause={offerNmc ? "NMC" : offerNtc ? (offerNtcModified ? "M-NTC" : "NTC") : "None"}
                          money={formatMoney}
                        />
                      )}
                      <div className="nd3-actions">
                        <button
                          type="button"
                          className="nd-btn nd-btn--primary nd3-primary"
                          disabled={busy || (isOfferSheet && selected.offer_sheet_pending)}
                          onClick={isOfferSheet ? submitSheet : submitSign}
                        >
                          {busy ? "Working…" : isOfferSheet ? "Tender offer sheet" : "Submit offer"}
                        </button>
                        {isOfferSheet ? null : (
                          <div className="nd3-secondary">
                        <button
                          type="button"
                          className=""
                          disabled={busy}
                          onClick={() =>
                            setFaChat((prev) => [
                              ...prev,
                              { who: "you", name: "You", text: `${offerLine({ aav: offerAavNum, years: offerYearsNum, clause: offerNmc ? "NMC" : offerNtc ? (offerNtcModified ? "modified no-trade" : "no-trade clause") : "", bonus: offerBonusNum })} Would he take that?` },
                              { who: "agent", name: deskPlayer?.agent?.name || "His agent", text: replyLine(response, { fallback: negoWillAccept ? "That would get his attention." : "You're going to have to do better than that." }) },
                            ].slice(-24))
                          }
                        >
                          Talk to agent
                        </button>
                          </div>
                        )}
                      </div>
                    </section>

                    <section className="nd3-panel" aria-label="Agent, player and tactics">
                      <div className="nd3-tabs" role="tablist">
                        {[
                          ["agent", "Agent"],
                          ["player", "Player"],
                          ...(isOfferSheet ? [] : [["tactics", "Tactics"]]),
                        ].map(([key, label]) => (
                          <button
                            key={key}
                            type="button"
                            role="tab"
                            aria-selected={faSideTab === key}
                            className={faSideTab === key ? "is-on" : ""}
                            onClick={() => setFaSideTab(key)}
                          >
                            {label}
                            {key === "agent" && competing.filter((o) => !o.is_user).length ? <small>{competing.filter((o) => !o.is_user).length} offers</small> : null}
                          </button>
                        ))}
                      </div>
                      <div className="nd3-panel__body">
                        {faSideTab === "agent" || (isOfferSheet && faSideTab === "tactics") ? (
                          <>
                      <NegotiationTranscript
                        agentName={deskPlayer?.agent?.name || "Agent"}
                        lines={[
                          ...openingLines({
                            kind: isOfferSheet ? "offer_sheet" : "ufa",
                            playerName: getPlayerName(deskPlayer),
                            agentName: deskPlayer?.agent?.name || "",
                            agentStyle: deskPlayer?.agent?.style_label || "",
                            askAav: deskPlayer.askingAav ?? deskPlayer.ask_aav_m ?? null,
                            askYears: deskPlayer.askingTerm ?? deskPlayer.asking_term ?? null,
                            clause: deskPlayer.wants_clause || "",
                            interest: selected.interest_to_user_label || "",
                            age: deskPlayer.age ?? null,
                            ovr: getPlayerOverall(deskPlayer),
                            competing: competing.filter((o) => !o.is_user).length,
                            circling: interested.length,
                            signLikelihood: selected.sign_likelihood ?? null,
                            rightsTeam: selected.rights_team_name || selected.rights_team_abbrev || "",
                            acceptCut: isOfferSheet ? null : negoAcceptCut,
                          }),
                          ...faChat,
                        ]}
                      />
                      {competing.length ? (
                        <div className="nd2-market">
                          <span className="nd2-market__label">Offers, ranked the way he ranks them</span>
                          {competing.slice(0, 5).map((o, i) => (
                            <div key={`${o.team_id}-${o.aav_m}`} className={`nd2-market__row${o.is_user ? " is-you" : ""}${i === 0 ? " is-lead" : ""}`}>
                              <span className="fad-board__rank">{i === 0 ? "👑" : i + 1}</span>
                              <TeamLogoBadge
                                teamLogo={resolveFranchiseTeamLogo(
                                  { abbrev: o.team_abbrev, team_abbrev: o.team_abbrev, name: o.team_name },
                                  o.team_name || o.team_abbrev
                                )}
                                teamName={o.team_name || o.team_abbrev}
                                size={20}
                                variant="circle"
                              />
                              <strong>{o.is_user ? "You" : o.team_abbrev || o.team_name}</strong>
                              {o.value_pct != null ? <i className="nd2-market__bar"><s style={{ width: `${Math.max(6, Number(o.value_pct) || 0)}%` }} /></i> : null}
                              <em>{formatMoney(o.aav_m)} × {o.years}</em>
                            </div>
                          ))}
                        </div>
                      ) : interested.length ? (
                        <div className="nd2-market">
                          <span className="nd2-market__label">Clubs circling</span>
                          <div className="nd2-market__logos">
                            {interested.map((t) => (
                              <TeamLogoBadge
                                key={t.team_id || t.team_abbrev}
                                teamLogo={resolveFranchiseTeamLogo(
                                  { abbrev: t.team_abbrev, team_abbrev: t.team_abbrev, name: t.team_name },
                                  t.team_name || t.team_abbrev
                                )}
                                teamName={t.team_name || t.team_abbrev}
                                size={24}
                                variant="circle"
                              />
                            ))}
                          </div>
                        </div>
                      ) : (
                        <p className="nd2-note">No other club has made an offer yet.</p>
                      )}
                          </>
                        ) : null}
                        {faSideTab === "player" ? (
                          <>
                            <NegotiationScoutCard playerId={selected.player_id || selected.id} fallback={deskPlayer} />
                            <InterestFactors
                              title="Why he'd sign here (or not)"
                              factors={response?.evaluation?.interest_factors || deskPlayer?.interest_factors}
                              fit={{
                                ...(response?.evaluation?.destination_fit || deskPlayer?.destination_fit || {}),
                                fit_premium_pct: response?.evaluation?.fit_premium_pct,
                              }}
                            />
                            {isOfferSheet ? null : (
                              <FaAnalyticsPanel analytics={faDetail?.free_agent?.fa_analytics} loading={faDetailLoading} />
                            )}
                      <details className="nd2-more">
                        <summary>Scouting report</summary>
                        {faDetailLoading ? <p className="nd2-note">Loading Stats Central…</p> : null}
                        <dl className="nd2-stats">
                          {[
                            ["GP", seasonStats.gp],
                            ["G", seasonStats.g ?? seasonStats.goals],
                            ["A", seasonStats.a ?? seasonStats.assists],
                            ["P", seasonStats.points ?? seasonStats.pts],
                            ["WAR", sc.war ?? seasonStats.war ?? deskPlayer.war],
                            ["+/-", seasonStats.plus_minus ?? seasonStats.pm],
                          ]
                            .filter(([, v]) => v != null && v !== "")
                            .map(([k, v]) => (
                              <div key={k}>
                                <dt>{k}</dt>
                                <dd>{k === "WAR" ? fmtWar(v) : fmtStat(v, 0)}</dd>
                              </div>
                            ))}
                        </dl>
                        {percentiles.length ? (
                          <div className="nd2-pctiles">
                            <span className="nd2-market__label">Against {sc.pool_size || percentiles.length} peers</span>
                            {percentiles.map((row) => (
                              <div key={row.key || row.label} className="nd2-pctile">
                                <span>{row.label}</span>
                                <i><b style={{ width: `${Math.max(2, Number(row.percentile) || 0)}%` }} /></i>
                                <strong>{fmtPctile(row.percentile)}</strong>
                              </div>
                            ))}
                          </div>
                        ) : null}
                        {previousTeams.length ? (
                          <div className="nd2-history">
                            <span className="nd2-market__label">Previous teams</span>
                            {previousTeams.slice(0, 4).map((t, i) => {
                              const st = t.stats || {};
                              const line = st.is_goalie
                                ? `${st.gp ?? "—"} GP · ${st.save_pct != null ? Number(st.save_pct).toFixed(3) : "—"} SV%`
                                : `${st.gp ?? "—"} GP · ${st.pts ?? st.points ?? "—"} PTS${st.war != null ? ` · ${fmtWar(st.war)} WAR` : ""}`;
                              return (
                                <p key={`${t.team || "club"}-${i}`}>
                                  <strong>{t.team || t.league || "—"}</strong> {[t.label, t.league, t.season].filter(Boolean).join(" · ")} · {line}
                                </p>
                              );
                            })}
                          </div>
                        ) : null}
                      </details>
                          </>
                        ) : null}
                        {faSideTab === "tactics" && !isOfferSheet ? (
                          <>
                            <NegotiationTactics
                              playerId={selected.player_id || selected.id}
                              disabled={busy}
                              onTranscript={(lines) => { setFaChat((prev) => [...prev, ...lines].slice(-40)); setFaSideTab("agent"); }}
                              onChanged={() => setFaMeetingRev((v) => v + 1)}
                            />
                            <NegotiationMeetingPanel
                              playerId={selected.player_id || selected.id}
                              onChanged={() => setFaMeetingRev((v) => v + 1)}
                            />
                          </>
                        ) : null}
                      </div>
                    </section>
                  </div>

                  <footer className="nd3-cap">
                    <div>
                      <span>Cap hit</span>
                      <b>{formatMoney(offerCapHitNum)}</b>
                    </div>
                    <div>
                      <span>Space now</span>
                      <b>{formatMoney(capSpace)}</b>
                    </div>
                    <div>
                      <span>Space after</span>
                      <b className={projectedSpace != null && projectedSpace < 0 ? "is-bad" : ""}>{projectedSpace != null ? formatMoney(projectedSpace) : "—"}</b>
                    </div>
                    <div className="nd3-capbar" title="Cap used after this offer">
                      <i
                        className={(capProj.capBarPct ?? 0) >= 100 ? "is-over" : (capProj.capBarPct ?? 0) >= 95 ? "is-tight" : ""}
                        style={{ width: `${Math.max(0, Math.min(100, capProj.capBarPct ?? 0))}%` }}
                      />
                      <em>{Math.round(capProj.capBarPct ?? 0)}% of the cap</em>
                    </div>
                  </footer>
                </div>
                </NegotiationRoom>
                </>
              )}
            </aside>
          </div>
        </div>
      }
      railContent={
        <div className={`${prefix}-rail-shell`}>
          <div className={`${prefix}-rail-tabs`} role="tablist">
            {[
              ["today", dayReport ? `Day ${dayReport.day ?? ""}` : "Signings"],
              ["wire", "Wire"],
              ["social", "Social"],
            ].map(([id, label]) => (
              <button
                key={id}
                type="button"
                role="tab"
                aria-selected={railTab === id}
                className={railTab === id ? "is-active" : ""}
                onClick={() => setRailTab(id)}
              >
                {label}
              </button>
            ))}
          </div>

          {railTab === "today" ? (
            <div className={`${prefix}-rail-scroll`}>
              {dayReport ? (
                <>
                  {safeArray(dayReport.userLost).length ? (
                    <section className={`${prefix}-day-block is-lost`}>
                      <h4>Lost to another club</h4>
                      {safeArray(dayReport.userLost).map((x) => (
                        <div key={`lost-${x.player_id}`} className={`${prefix}-day-row is-lost`}>
                          <div className={`${prefix}-day-main`}>
                            <strong>{x.name}</strong>
                            <em>
                              Signed with {x.signed_team_name || x.signed_team_abbrev || "another club"}
                              {x.your_aav_m != null ? ` · your offer ${formatMoney(x.your_aav_m)} × ${x.your_years}y` : ""}
                            </em>
                          </div>
                          <span className={`${prefix}-day-terms`}>
                            {x.aav_m != null ? formatMoney(x.aav_m) : "—"}
                            <i>× {x.years || "?"}y</i>
                          </span>
                        </div>
                      ))}
                    </section>
                  ) : null}
                  {safeArray(dayReport.userSigned).length ? (
                    <section className={`${prefix}-day-block is-won`}>
                      <h4>Signed with you</h4>
                      {safeArray(dayReport.userSigned).map((x) => (
                        <FaSigningRow
                          key={`won-${x.player_id}`}
                          prefix={prefix}
                          tone="won"
                          row={{ ...x, team_name: "Your club", team_abbrev: franchiseState?.team?.abbreviation }}
                        />
                      ))}
                    </section>
                  ) : null}
                  {safeArray(dayReport.userRejected).length ? (
                    <section className={`${prefix}-day-block is-lost`}>
                      <h4>Turned you down</h4>
                      {safeArray(dayReport.userRejected).map((x) => (
                        <p key={`rej-${x.player_id}`} className={`${prefix}-day-note`}>
                          <strong>{x.name || x.player_id}</strong> — {x.feedback || x.reason || "declined"}
                        </p>
                      ))}
                    </section>
                  ) : null}
                  <section className={`${prefix}-day-block`}>
                    <h4>
                      {dayReport.days > 1 ? `Signings · last ${dayReport.days} days` : `Signings · day ${dayReport.day ?? ""}`}
                      <span>{safeArray(dayReport.signings).length}</span>
                    </h4>
                    {safeArray(dayReport.signings).length ? (
                      safeArray(dayReport.signings).map((x, i) => (
                        <FaSigningRow key={`sig-${x.player_id}-${i}`} prefix={prefix} row={x} />
                      ))
                    ) : (
                      <p className={`${prefix}-empty`}>Quiet day — nobody signed.</p>
                    )}
                  </section>
                </>
              ) : (
                <section className={`${prefix}-day-block`}>
                  <h4>
                    Latest signings <span>{recent.length}</span>
                  </h4>
                  {recent.length ? (
                    [...recent].reverse().map((x, i) => (
                      <FaSigningRow key={`recent-${x.player_id}-${i}`} prefix={prefix} row={x} />
                    ))
                  ) : (
                    <p className={`${prefix}-empty`}>Sim Day to see who signs where.</p>
                  )}
                </section>
              )}
            </div>
          ) : null}

          {railTab === "wire" ? (
            <div className={`${prefix}-rail-scroll`}>
              {dedupeWire(news.length ? news : recent).slice(-24).reverse().map((n, i) => (
                <p key={`${n.text || n.player_id || "wire"}-${i}`} className={`${prefix}-wire-item is-${n.kind || "market"}`}>
                  {n.text ||
                    [
                      n.team_name || n.team_abbrev || "A club",
                      n.name || n.player_id,
                      n.aav_m != null ? `${n.aav_m}M × ${n.years || "?"}y` : null,
                    ]
                      .filter(Boolean)
                      .join(" · ")}
                </p>
              ))}
              {!news.length && !recent.length ? (
                <p className={`${prefix}-empty`}>Submit offers or Sim Day — signings and pending decisions land here.</p>
              ) : null}
            </div>
          ) : null}

          {railTab === "social" ? (
            <div className={`${prefix}-rail-scroll`}>
              {/* Same posts as the Social tab's Free agency pill, with reactions. */}
              <EventMediaBar event="fa" rev={`${socialRev}:${franchiseState?.calendar_cursor ?? ""}:${safeArray(market?.recent_league_signings).length}`}
                userTeamId={String(franchiseState?.user_team_id ?? "")} className="evmb--rail" />
            </div>
          ) : null}
        </div>
      }
    />
    </>
  );
}

export function SalaryCapEventMenu({ franchiseState = {}, eventData = {}, onContinue, onBack }) {
  return (
    <CapReportBoard
      franchiseState={franchiseState}
      eventData={eventData}
      onContinue={onContinue}
      onBack={onBack}
    />
  );
}

export function DevelopmentReportEventMenu(props) {
  return <ProspectDevelopmentMenu {...props} />;
}

export function RosterCleanupEventMenu({ franchiseState = {}, eventData = {}, onContinue, onBack }) {
  const prefix = "cleanup";
  const raw = pickFranchiseData(franchiseState, eventData, [
    "roster_cleanup",
    "roster_issues",
    "offseason.roster_cleanup",
  ]) || {};
  const blocking = safeArray(raw.blocking?.length ? raw.blocking : (raw.issues || []).map((m) => ({ message: m })));
  const warnings = safeArray(raw.warnings?.length ? raw.warnings : (raw.warning_messages || []).map((m) => ({ message: m })));
  const canGenerate = Boolean(raw.valid ?? franchiseState?.flags?.can_generate_next_season);
  const nhlCount = raw.nhl_roster_count;
  const nhlMin = raw.nhl_roster_min ?? 20;
  const nhlMax = raw.nhl_roster_max ?? 23;
  const minF = raw.min_forwards ?? 12;
  const minD = raw.min_defense ?? 6;
  const minG = raw.min_goalies ?? 2;
  const forwards = raw.forward_count;
  const defense = raw.defense_count;
  const goalies = raw.goalie_count;
  const irCount = raw.ir_count;
  const ltirCount = raw.ltir_count;
  const resolveRoute = String(blocking[0]?.route || "free_agency").toLowerCase();
  const resolveStage = resolveRoute.includes("re_sign") || resolveRoute.includes("resign")
    ? "re_sign"
    : "free_agency";

  return (
    <CinematicEventShell
      prefix={prefix}
      phaseLabel="ROSTER COMPLIANCE"
      titleVariant="compliance"
      seasonLabel={seasonLabel(franchiseState)}
      title="Roster Check"
      eyebrow="Pre-season compliance sheet"
      ctaLabel={canGenerate ? "Generate Next Season" : "Resolve Blocking Issues"}
      tickerItems={["ROSTER CHECK", "COMPLIANCE", "FINAL REVIEW", "READY TO GO"]}
      onContinue={onContinue}
      onBack={onBack}
      heroContent={
        <div className={`${prefix}-meta`}>
          <span className={`${prefix}-chip`} title="Active NHL roster (excludes buried, IR, LTIR)">
            Active roster {nhlCount ?? "—"} (needs {nhlMin}–{nhlMax})
          </span>
          {[
            ["Forwards", forwards, minF],
            ["Defence", defense, minD],
            ["Goalies", goalies, minG],
          ].map(([label, have, need]) => (
            <span key={label} className={`${prefix}-chip${have != null && have < need ? " is-blocked" : ""}`}>
              {label} {have ?? "—"} (needs {need})
            </span>
          ))}
          {irCount != null || ltirCount != null ? (
            <span className={`${prefix}-chip`}>
              IR {irCount ?? 0} · LTIR {ltirCount ?? 0}
            </span>
          ) : null}
          <span className={`${prefix}-chip`}>Space {formatMoney(raw.cap_space_m)}</span>
          <span className={`${prefix}-chip`}>
            Contracts {raw.contract_slots_used ?? "—"} of {raw.contract_slots_limit ?? "—"}
          </span>
          <span className={`${prefix}-chip ${canGenerate ? "is-ready" : "is-blocked"}`}>
            {canGenerate ? "Ready" : "Blocked"}
          </span>
        </div>
      }
      railTitle="Compliance"
      railContent={
        <>
          {blocking.length ? (
            blocking.map((item, i) => (
              <Card
                key={`b-${i}`}
                prefix={prefix}
                title={String(item.message || item)}
                details={[
                  item.route
                    ? `Resolve in ${item.route === "free_agency" ? "Free Agency" : humanizeLabel(item.route)}`
                    : "Blocking",
                ].filter(Boolean)}
                active
              />
            ))
          ) : null}
          {warnings.length ? (
            warnings.map((item, i) => (
              <Card
                key={`w-${i}`}
                prefix={prefix}
                title={String(item.message || item)}
                details={["Warning"]}
              />
            ))
          ) : null}
          {!blocking.length && !warnings.length ? (
            <p className={`${prefix}-empty`}>No roster issues flagged</p>
          ) : null}
          {!canGenerate ? (
            <p className={`${prefix}-empty`}>
              Generate stays locked until blocking issues clear.
              {" "}
              Use Resolve Blocking Issues to return to {resolveStage === "re_sign" ? "Re-Sign" : "Free Agency"}.
            </p>
          ) : null}
        </>
      }
    />
  );
}

export function NextSeasonRevealEventMenu({ franchiseState = {}, eventData = {}, onContinue, onBack }) {
  const prefix = "nextseason";
  const raw = pickFranchiseData(franchiseState, eventData, [
    "next_season",
    "calendar_summary",
  ]) || {};
  const year = raw.season_year || franchiseState?.season_year;
  // Skip markers without a name; an untitled card says nothing.
  const markers = safeArray(raw.calendar_markers).filter((m) => m && (m.label || m.key)).slice(0, 6);

  return (
    <CinematicEventShell
      prefix={prefix}
      phaseLabel="SEASON COUNTDOWN"
      titleVariant="countdown"
      seasonLabel={raw.season_label || (year ? `${year}–${Number(year) + 1}` : "")}
      title="New Season"
      eyebrow="Calendar locked · camp opens soon"
      ctaLabel="Enter Preseason"
      tickerItems={["NEW YEAR", "CAMP OPENS", "THE CHASE RETURNS", "FRANCHISE CONTINUES"]}
      onContinue={onContinue}
      onBack={onBack}
      heroContent={
        <>
          <p className={`${prefix}-hero-name`}>{raw.season_label || year || "Next Season"}</p>
          <div className={`${prefix}-meta`}>
            {raw.opening_night ? <span className={`${prefix}-chip`}>Opening {raw.opening_night}</span> : null}
            {raw.preseason_start ? <span className={`${prefix}-chip`}>Camp {raw.preseason_start}</span> : null}
            {raw.first_opponent ? <span className={`${prefix}-chip`}>vs {raw.first_opponent}</span> : null}
            {raw.salary_cap_m != null ? <span className={`${prefix}-chip`}>Cap ${raw.salary_cap_m}M</span> : null}
            <span className={`${prefix}-chip`}>{raw.generation_status || "ready"}</span>
          </div>
        </>
      }
      railTitle="Season Preview"
      railContent={
        <>
          {raw.schedule_games != null ? (
            <Card prefix={prefix} title="Schedule Ready" details={[`${raw.schedule_games} games mapped`]} />
          ) : null}
          {markers.map((m, i) => (
            <Card
              key={m.key || i}
              prefix={prefix}
              title={m.label || String(m.key).replace(/_/g, " ")}
              details={[m.iso].filter(Boolean)}
            />
          ))}
          {!raw.schedule_games ? <p className={`${prefix}-empty`}>Generate next season to load calendar</p> : null}
        </>
      }
    />
  );
}

function humanizeLabel(value) {
  if (value == null || value === "") return null;
  return String(value)
    .replace(/[_-]+/g, " ")
    .replace(/\s+/g, " ")
    .trim()
    .replace(/\b\w/g, (c) => c.toUpperCase());
}


const PROSPECT_RIGHTS_TABS = [];

function parseContractSlots(payload) {
  const used =
    payload?.contract_slots_used != null ? Number(payload.contract_slots_used) : null;
  const limit =
    payload?.contract_slots_limit != null ? Number(payload.contract_slots_limit) : 50;
  if (used != null && !Number.isNaN(used)) {
    return { used, limit: Number.isNaN(limit) ? 50 : limit };
  }
  const raw = String(payload?.contracts || "");
  const m = raw.match(/(\d+)\s*\/\s*(\d+)/);
  if (m) return { used: Number(m[1]), limit: Number(m[2]) };
  return { used: null, limit: 50 };
}

function buildDecisionPackages(focus) {
  const actions = safeArray(focus?.available_actions);
  const byId = Object.fromEntries(actions.map((a) => [a.id, a]));
  const templates = safeArray(focus?.offer_templates);
  const packages = [];

  if (templates.length) {
    templates.forEach((t) => {
      packages.push({
        packageId: `elc_${t.template_id}`,
        kind: "elc",
        section: "sign",
        actionId: "sign_elc",
        templateId: t.template_id,
        title: t.label,
        blurb: t.summary,
        termYears: t.term_years,
        aavDisplay: t.aav_display,
        signingBonusDisplay: t.signing_bonus_display,
        scheduleA: t.schedule_a_display,
        scheduleB: t.schedule_b_display,
        slide: t.slide_eligible,
        action: byId.sign_elc,
        recommended: t.template_id === "standard_elc" && focus?.recommended_action === "sign_elc",
        disabled: byId.sign_elc?.enabled === false,
      });
    });
  } else if (byId.sign_elc) {
    packages.push({
      packageId: "elc_standard",
      kind: "elc",
      section: "sign",
      actionId: "sign_elc",
      templateId: "standard_elc",
      title: byId.sign_elc.label || "Offer ELC",
      blurb: byId.sign_elc.summary || "Entry-level contract",
      action: byId.sign_elc,
      recommended: focus?.recommended_action === "sign_elc",
      disabled: byId.sign_elc.enabled === false,
    });
  }

  const development = [
    "return_junior",
    "keep_college",
    "keep_europe",
    "assign_ahl",
    "invite_camp",
  ];
  development.forEach((id) => {
    const action = byId[id];
    if (!action) return;
    packages.push({
      packageId: `path_${id}`,
      kind: "path",
      section: "development",
      actionId: id,
      title: action.label || humanizeLabel(id),
      blurb: action.summary || action.blocked_reason || action.warning || "",
      action,
      recommended: action.id === focus?.recommended_action,
      disabled: action.enabled === false,
    });
  });

  ["keep_unsigned", "delay", "allow_expire"].forEach((id) => {
    const action = byId[id];
    if (!action) return;
    packages.push({
      packageId: `path_${id}`,
      kind: "path",
      section: "rights",
      actionId: id,
      title: action.label || humanizeLabel(id),
      blurb: action.summary || action.warning || "",
      action,
      recommended: action.id === focus?.recommended_action,
      disabled: action.enabled === false,
    });
  });

  return packages;
}

/* ── Rights Desk helpers (dossier-style layout) ── */
const PR_LEAGUE_ACRONYMS = /\b(ncaa|chl|ohl|whl|qmjhl|ushl|ahl|echl|shl|khl|nhl|vhl|mhl|bchl|ajhl|nll|u18|u20)\b/gi;
function prLeagueName(raw) {
  const s = String(raw || "").replace(/^CHL_/, "").replace(/_/g, " ").trim();
  if (!s) return "";
  return s
    .replace(/\b\w/g, (c) => c.toUpperCase())
    .replace(PR_LEAGUE_ACRONYMS, (m) => m.toUpperCase())
    .replace(/\bNCAA College\b/, "NCAA");
}
function prLeague(p) {
  const raw = p?.current_league || p?.returning_to || p?.league || p?.season_stats?.league || "";
  return prLeagueName(raw);
}
function prPositionName(pos) {
  const P = String(pos || "").toUpperCase();
  return { C: "Center", LW: "Left wing", RW: "Right wing", D: "Defense", LD: "Defense", RD: "Defense", G: "Goalie" }[P] || P;
}
function prDraftLine(p) {
  const bits = [];
  if (p?.draft_year) bits.push(`Drafted ${p.draft_year}`);
  if (p?.draft_round) bits.push(`Round ${p.draft_round}`);
  const pick = p?.draft_overall_pick ?? p?.draft_pick;
  if (pick) bits.push(`#${pick} overall`);
  const ys = Number(p?.years_since_drafted);
  if (Number.isFinite(ys) && ys >= 1) bits.push(`${ys} year${ys === 1 ? "" : "s"} in the system`);
  return bits.join(" · ") || "Unsigned prospect";
}
function prTierKey(pot) {
  const n = Number(pot);
  if (!Number.isFinite(n)) return "none";
  return n >= 88 ? "elite" : n >= 84 ? "high" : n >= 79 ? "mid" : "low";
}
function prTier(pot, pos) {
  const n = Number(pot);
  if (!Number.isFinite(n)) return null;
  const P = String(pos || "").toUpperCase();
  const grp = P.includes("G") ? "G" : P.startsWith("D") || P === "LD" || P === "RD" ? "D" : "F";
  const names = {
    F: ["First-line ceiling", "Top-six ceiling", "Middle-six ceiling", "Depth ceiling"],
    D: ["Top-pair ceiling", "Top-four ceiling", "Third-pair ceiling", "Depth ceiling"],
    G: ["Franchise starter", "Starter ceiling", "Backup ceiling", "Depth ceiling"],
  }[grp];
  return names[n >= 88 ? 0 : n >= 84 ? 1 : n >= 79 ? 2 : 3];
}
function prDeadlineYear(p) {
  const d = String(p?.rights_signing_deadline || p?.rights_through || p?.rights_expiry_year || "");
  const m = d.match(/(\d{4})/);
  return m ? Number(m[1]) : null;
}
function prDeadlineUrgent(p, seasonYear) {
  const y = prDeadlineYear(p);
  return y != null && seasonYear != null && y <= Number(seasonYear) + 1;
}
function prDate(raw) {
  const m = String(raw || "").match(/^(\d{4})-(\d{2})-(\d{2})/);
  if (!m) return String(raw || "—");
  const months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  return `${months[Number(m[2]) - 1]} ${Number(m[3])}, ${m[1]}`;
}
const PR_PATH_BLURBS = {
  keep_unsigned: "Hold his rights. No contract, no slot used.",
  delay: "Come back to him before this offseason ends.",
  allow_expire: "Let his rights lapse. He becomes a free agent.",
};
function prPathBlurb(pkg) {
  return PR_PATH_BLURBS[pkg?.actionId] || pkg?.blurb || "";
}
function prMeterTone(pct) {
  const n = Number(pct);
  if (!Number.isFinite(n)) return "none";
  return n >= 75 ? "good" : n >= 50 ? "mid" : "bad";
}
function prMoneyM(display) {
  const m = String(display || "").replace(/,/g, "").match(/\$?\s*([\d.]+)\s*([KkMm])?/);
  if (!m) return null;
  const n = Number(m[1]);
  if (!Number.isFinite(n)) return null;
  const unit = (m[2] || "").toUpperCase();
  return unit === "M" ? n : unit === "K" ? n / 1000 : n / 1e6;
}
function prMoneyLabel(m) {
  const n = Number(m) || 0;
  return n >= 1 ? `$${n.toFixed(2)}M` : `$${Math.round(n * 1000)}K`;
}
function PrFlag({ country }) {
  const iso = resolveCountryCode(country);
  const src = iso ? `https://flagcdn.com/w80/${iso.toLowerCase()}.png` : flagApiUrl(country, 32);
  if (!src) return null;
  return <img src={src} alt="" onError={(e) => { e.currentTarget.style.display = "none"; }} />;
}

/** The prospect at a glance: season line, where he plays, draft slot, rights clock. */
/** What he needs to sign, line by line, against what you have on the table. */
function NegoDealChecklist({ evaluation, desk, offerAav, offerYears, clause, money }) {
  const ev = evaluation || {};
  const ask = Number(ev.team_ask_aav_m ?? ev.want_aav_m ?? desk.askingAav ?? desk.ask_aav_m);
  const wantYears = Number(ev.want_years ?? desk.askingTerm ?? desk.asking_term);
  const wantClause = String(ev.preferred_clause || desk.wants_clause || "None");
  const premium = Number(ev.fit_premium_pct) || 0;
  const cityAsk = Number.isFinite(ask) ? ask * (1 + premium / 100) : null;
  const rival = ev.best_rival_offer;
  const yrs = Number(offerYears);
  const rank = { None: 0, NTC: 1, "M-NTC": 1, NMC: 2 };
  const rows = [];
  if (Number.isFinite(ask)) {
    rows.push({
      k: "Money", ok: offerAav >= ask - 0.05,
      need: money(ask), have: money(offerAav),
      note: offerAav >= ask ? `${Math.round((offerAav / ask - 1) * 100)}% over his ask` : `${money(ask - offerAav)} short`,
    });
  }
  if (premium > 0.5 && cityAsk) {
    rows.push({
      k: "City premium", ok: offerAav >= cityAsk - 0.05,
      need: money(cityAsk), have: money(offerAav), note: `Needs ${Math.round(premium)}% over the ask to come here`,
    });
  }
  if (Number.isFinite(wantYears) && wantYears > 0) {
    rows.push({ k: "Term", ok: yrs >= Math.max(1, wantYears - 1), need: `${wantYears} yrs`, have: `${yrs} yrs`, note: yrs >= wantYears - 1 ? "Close enough" : "Wants more term" });
  }
  if (wantClause && wantClause !== "None") {
    rows.push({ k: "Protection", ok: (rank[clause] ?? 0) >= (rank[wantClause] ?? 0), need: wantClause, have: clause || "None", note: "" });
  }
  if (rival && Number(rival.aav_m) > 0) {
    rows.push({
      k: "Best rival", ok: offerAav >= Number(rival.aav_m), need: `${rival.team_abbrev || rival.team_name} ${money(rival.aav_m)} × ${rival.years}`,
      have: money(offerAav), note: offerAav >= Number(rival.aav_m) ? "You lead the market" : "Outbid",
    });
  }
  if (!rows.length) return null;
  const met = rows.filter((r) => r.ok).length;
  return (
    <div className="nd2-check" aria-label="What he needs to sign">
      <div className="nd2-check__head">
        <span>What he needs</span>
        <em>{met} of {rows.length} met</em>
      </div>
      <div className="nd2-check__grid">
        <span className="nd2-check__col">Check</span>
        <span className="nd2-check__col">He wants</span>
        <span className="nd2-check__col">You offer</span>
        {rows.map((r) => (
          <React.Fragment key={r.k}>
            <span className={`nd2-check__k ${r.ok ? "is-ok" : "is-no"}`}><i>{r.ok ? "✓" : "✗"}</i>{r.k}</span>
            <span className="nd2-check__v">{r.need}</span>
            <span className={`nd2-check__v ${r.ok ? "is-ok" : "is-no"}`}>{r.have}{r.note ? <small>{r.note}</small> : null}</span>
          </React.Fragment>
        ))}
      </div>
      {ev.reason && !ev.accepted ? <p className="nd2-check__why">{ev.reason}</p> : null}
    </div>
  );
}

function PrStatStrip({ focus, seasonYear }) {
  const st = focus?.season_stats || focus?.key_stats || null;
  const isG = String(focus?.position || "").toUpperCase() === "G";
  const tiles = [];
  if (st) {
    const gp = Number(st.gp || 0);
    if (isG) {
      tiles.push(["GP", gp], ["Wins", st.wins ?? "—"], ["Save %", st.save_pct != null ? Number(st.save_pct).toFixed(3).replace(/^0/, "") : "—"]);
    } else {
      const pts = Number(st.points ?? (Number(st.goals || 0) + Number(st.assists || 0)));
      tiles.push(["GP", gp], ["G", st.goals ?? 0], ["A", st.assists ?? 0], ["P", pts], ["P/GP", gp ? (pts / gp).toFixed(2) : "—"]);
    }
  }
  const league = prLeague(focus);
  const pick = focus?.draft_overall_pick ?? focus?.draft_pick;
  const through = Number(focus?.rights_through ?? focus?.rights_expiry_year);
  const yearsLeft = Number.isFinite(through) && seasonYear != null ? Math.max(0, through - Number(seasonYear)) : null;
  return (
    <section className="pr2-strip" aria-label="Prospect at a glance">
      <div className="pr2-strip__group">
        <span className="pr2-strip__kick">{st?.league ? `This season · ${prLeagueName(st.league)}` : "This season"}</span>
        <div className="pr2-strip__tiles">
          {tiles.length ? tiles.map(([k, v]) => (
            <div key={k} className="pr2-tile"><small>{k}</small><b>{v}</b></div>
          )) : <p className="pr2-strip__none">No games on record this season.</p>}
        </div>
      </div>
      <div className="pr2-strip__facts">
        <div className="pr2-fact"><small>Plays in</small><b>{league || "—"}</b></div>
        <div className="pr2-fact"><small>Drafted</small><b>{pick ? `#${pick}${focus?.draft_year ? ` · ${focus.draft_year}` : ""}` : focus?.draft_year || "—"}</b></div>
        <div className={`pr2-fact${yearsLeft != null && yearsLeft <= 1 ? " is-hot" : ""}`}>
          <small>Rights clock</small>
          <b>{yearsLeft == null ? "—" : yearsLeft === 0 ? "Expires this summer" : `${yearsLeft} year${yearsLeft === 1 ? "" : "s"} left`}</b>
        </div>
      </div>
    </section>
  );
}

export function ProspectRightsEventMenu({ franchiseState = {}, eventData = {}, onContinue, onBack }) {
  const prefix = "prospectrights";
  const initial =
    pickFranchiseData(franchiseState, eventData, ["prospect_rights", "offseason.prospect_rights"]) ||
    {};
  const [payload, setPayload] = React.useState(initial);
  const [selectedId, setSelectedId] = React.useState(() =>
    safeArray(initial.prospects)[0]?.player_id != null
      ? String(safeArray(initial.prospects)[0].player_id)
      : null
  );
  const [selectedPackageId, setSelectedPackageId] = React.useState(null);
  const [preview, setPreview] = React.useState(null);
  const [busy, setBusy] = React.useState(false);
  const [error, setError] = React.useState("");
  const [feedback, setFeedback] = React.useState("");
  const [dealPopup, setDealPopup] = React.useState(null);
  const railItemRefs = React.useRef({});

  const prospects = safeArray(payload?.prospects);
  const warnings = safeArray(payload?.warning_reasons);
  const seasonYear = payload?.season_year || franchiseState?.season_year || franchiseState?.seasonYear;
  const slots = parseContractSlots(payload);

  const sortedProspects = React.useMemo(() => {
    return [...prospects].sort((a, b) => {
      const oa = Number(a?.overall ?? a?.ovr ?? 0);
      const ob = Number(b?.overall ?? b?.ovr ?? 0);
      if (ob !== oa) return ob - oa;
      const pa = Number(a?.potential ?? a?.potential_score ?? 0);
      const pb = Number(b?.potential ?? b?.potential_score ?? 0);
      if (pb !== pa) return pb - pa;
      const ea = Number(a?.rights_through ?? a?.rights_expiry_year ?? 9999);
      const eb = Number(b?.rights_through ?? b?.rights_expiry_year ?? 9999);
      return ea - eb;
    });
  }, [prospects]);
  const expiringSoon = sortedProspects.filter((p) => {
    const through = Number(p?.rights_through ?? p?.rights_expiry_year);
    return Number.isFinite(through) && seasonYear != null && through <= Number(seasonYear) + 1;
  });
  const [leaveArmed, setLeaveArmed] = React.useState(false);
  const handleLeave = () => {
    if (expiringSoon.length && !leaveArmed) {
      setLeaveArmed(true);
      setError(
        `Warning: ${expiringSoon.length} prospect${expiringSoon.length === 1 ? "" : "s"} have rights expiring this offseason. Continue again to leave.`
      );
      return;
    }
    onContinue?.();
  };

  React.useEffect(() => {
    if (!prospects.length) {
      setSelectedId(null);
      return;
    }
    if (!prospects.some((p) => String(p?.player_id) === String(selectedId))) {
      setSelectedId(prospects[0]?.player_id != null ? String(prospects[0].player_id) : null);
    }
  }, [prospects, selectedId]);

  const focus =
    prospects.find((p) => String(p?.player_id) === String(selectedId)) || prospects[0] || null;
  const packages = React.useMemo(() => buildDecisionPackages(focus), [focus]);
  const selectedPackage =
    packages.find((p) => p.packageId === selectedPackageId) ||
    packages.find((p) => p.recommended && !p.disabled) ||
    packages.find((p) => !p.disabled) ||
    null;
  const isSigning = selectedPackage?.kind === "elc";
  const [assignmentPlanOverride, setAssignmentPlanOverride] = React.useState(null);
  // Negotiated ELC bonus money ($M). null = the package's template amounts.
  const [elcBonus, setElcBonus] = React.useState({ sb: null, sa: null });
  const elcLegal = focus?.legal_elc_terms || {};
  React.useEffect(() => {
    setElcBonus({ sb: null, sa: null });
  }, [selectedPackage?.packageId]);
  const assignmentOptions = safeArray(focus?.legal_elc_terms?.assignment_options);
  const defaultAssignmentPlanId = assignmentOptions.find((o) => o.enabled)?.id || null;
  const effectiveAssignmentPlan = assignmentOptions.some(
    (o) => o.id === assignmentPlanOverride && o.enabled
  )
    ? assignmentPlanOverride
    : defaultAssignmentPlanId;

  React.useEffect(() => {
    setError("");
    setFeedback("");
    setPreview(null);
    setAssignmentPlanOverride(null);
    setElcBonus({ sb: null, sa: null });
    if (!focus) {
      setSelectedPackageId(null);
      return;
    }
    const pkgs = buildDecisionPackages(focus);
    setSelectedPackageId(
      pkgs.find((p) => p.recommended && !p.disabled)?.packageId ||
        pkgs.find((p) => !p.disabled)?.packageId ||
        null
    );
  }, [focus?.player_id]); // eslint-disable-line react-hooks/exhaustive-deps

  React.useEffect(() => {
    let cancelled = false;
    const run = async () => {
      if (!focus?.player_id || !selectedPackage || selectedPackage.kind !== "elc") {
        setPreview(null);
        return;
      }
      try {
        const result = await previewElcOffer({
          player_id: focus.player_id,
          template_id: selectedPackage.templateId || "standard_elc",
          assignment_plan: effectiveAssignmentPlan,
          signing_bonus_total_m: elcBonus.sb ?? undefined,
          schedule_a_bonus_m: elcBonus.sa ?? undefined,
        });
        if (!cancelled) setPreview(result);
      } catch (err) {
        if (!cancelled) setPreview(null);
      }
    };
    run();
    return () => {
      cancelled = true;
    };
  }, [focus?.player_id, selectedPackage?.packageId, selectedPackage?.templateId, effectiveAssignmentPlan, elcBonus.sb, elcBonus.sa]);

  const offer = preview?.offer || null;
  const acceptance = preview?.acceptance || focus?.elc_acceptance_summary || null;
  const signingResult = preview?.signing_result || null;
  const slotPreview = preview?.slot_preview || null;
  const ovr = focus?.overall != null ? focus.overall : getPlayerOverall(focus);
  const pot =
    focus?.potential != null
      ? focus.potential
      : focus?.potential_score != null
        ? focus.potential_score
        : focus?.pot != null
          ? focus.pot
          : null;

  const sbMax = Number(elcLegal.max_signing_bonus_total_m || 0.285) * (Number(offer?.term_years || 3) / 3);
  const saMax = Number(elcLegal.max_schedule_a_m || 0.2125);

  const onRailKeyDown = (e, id) => {
    if (!sortedProspects.length) return;
    const ids = sortedProspects.map((p) => String(p.player_id));
    const idx = Math.max(0, ids.indexOf(String(selectedId)));
    if (e.key === "ArrowDown" || e.key === "ArrowRight") {
      e.preventDefault();
      setSelectedId(ids[Math.min(ids.length - 1, idx + 1)]);
    } else if (e.key === "ArrowUp" || e.key === "ArrowLeft") {
      e.preventDefault();
      setSelectedId(ids[Math.max(0, idx - 1)]);
    } else if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      setSelectedId(String(id));
    }
  };

  const applyDecision = async () => {
    if (!focus?.player_id || !selectedPackage?.actionId || selectedPackage.disabled || busy) return;
    setBusy(true);
    setError("");
    setFeedback("");
    try {
      let result;
      if (selectedPackage.kind === "elc") {
        result = await submitElcOffer({
          player_id: focus.player_id,
          template_id: selectedPackage.templateId || "standard_elc",
          assignment_plan: offer?.assignment_plan,
          development_promise: offer?.development_promise,
          term_years: offer?.term_years,
          signing_bonus_total_m: elcBonus.sb ?? undefined,
          schedule_a_bonus_m: elcBonus.sa ?? undefined,
          idempotency_key: offer?.offer_id,
        });
      } else {
        result = await prospectRightsDecision({
          player_id: focus.player_id,
          action_id: selectedPackage.actionId,
        });
      }
      if (result?.prospect_rights) setPayload(result.prospect_rights);
      const playerName = focus.name || getPlayerName(focus);
      if (result?.ok && (result?.signed || selectedPackage.kind !== "elc")) {
        const assignmentFailed = selectedPackage.kind === "elc" && result?.assignment_ok === false;
        setFeedback(
          selectedPackage.kind === "elc"
            ? assignmentFailed
              ? `${playerName} signed, but the requested assignment failed: ${result?.assignment?.reason || "see roster."}`
              : `${playerName} signed — ${selectedPackage.title}.`
            : `Recorded: ${selectedPackage.title}.`
        );
        if (selectedPackage.kind === "elc" || result?.signed) {
          setDealPopup({
            tone: "accept",
            kicker: "Prospect re-sign",
            title: result?.signed || selectedPackage.kind === "elc" ? "Deal accepted" : "Decision recorded",
            player: playerName,
            body:
              selectedPackage.kind === "elc"
                ? `${playerName} signed the ${selectedPackage.title}.`
                : `Recorded: ${selectedPackage.title}.`,
            terms: offer?.aav_display || null,
            cta: "Continue",
          });
        } else {
          setDealPopup({
            tone: "accept",
            kicker: "Prospect rights",
            title: "Decision recorded",
            player: playerName,
            body: `Recorded: ${selectedPackage.title}.`,
            cta: "Continue",
          });
        }
      } else if (!result?.ok) {
        const declineReasons = safeArray(result?.decision?.reasons || result?.acceptance?.reasons);
        const counter = result?.counter_offer?.message;
        // The agent's counter names numbers: load them on the desk to accept or haggle.
        if (result?.counter_offer?.signing_bonus_total_m != null) {
          setElcBonus({
            sb: Number(result.counter_offer.signing_bonus_total_m),
            sa: Number(result.counter_offer.schedule_a_bonus_m ?? elcBonus.sa ?? 0),
          });
        }
        const denyBody =
          result?.reason === "prospect_declined"
            ? ["Prospect declined.", counter, ...declineReasons.slice(0, 2)].filter(Boolean).join(" ")
            : result?.validation?.user_message ||
              result?.reason ||
              result?.user_message ||
              result?.message ||
              "Decision failed";
        setError(denyBody);
        setDealPopup({
          tone: "deny",
          kicker: "Prospect re-sign",
          title: result?.reason === "prospect_declined" ? "Deal declined" : "Could not complete",
          player: playerName,
          body: denyBody,
          cta: "Close",
        });
      }
    } catch (err) {
      setError(err?.message || "Could not apply rights decision");
    } finally {
      setBusy(false);
    }
  };

  const applyLabel = isSigning
    ? busy
      ? "Submitting…"
      : `Sign ${selectedPackage?.title || "ELC"}`
    : busy
      ? "Applying…"
      : `Confirm: ${selectedPackage?.title || "Decision"}`;

  const sectionPackages = (section) => packages.filter((p) => p.section === section);

  return (
    <>
    <DealOutcomeModal prefix={prefix} deal={dealPopup} onClose={() => setDealPopup(null)} />
    <CinematicEventShell
      prefix={prefix}
      phaseLabel="RIGHTS DESK"
      phaseStyle="text"
      titleVariant="rights"
      seasonLabel={seasonLabel(franchiseState)}
      title="Prospect Rights"
      hideTitle
      hideEyebrow
      ctaLabel="Continue to Re-Sign"
      tickerItems={PROSPECT_RIGHTS_TABS}
      persistRevealKey="prospectrights-revealed"
      footerAlign="split"
      onContinue={handleLeave}
      onBack={onBack}
      railTitle="Unsigned prospects"
      railHint={prospects.length ? "↑↓ switch" : null}
      rootClassName="pr-desk"
      hideTicker
      heroContent={
        focus ? (
          <div className={`${prefix}-workspace pr pr2`}>
            {warnings[0] ? <p className="pr2-alert" role="status">{warnings[0]}</p> : null}

            {/* ── who he is: dossier paper card ── */}
            <header className="pr2-card">
              <div className="pr2-face">
                <PlayerHeadshot player={{ ...focus, id: focus.player_id }} size="lg" showFlag={false} />
              </div>
              <div className="pr2-who">
                <span className="pr2-tag">{prDraftLine(focus)}</span>
                <h3 className="pr2-name">
                  {focus.nationality || focus.country ? (
                    <span className="pr2-flag">
                      <PrFlag country={focus.nationality || focus.country} />
                    </span>
                  ) : null}
                  {focus.name || getPlayerName(focus)}
                </h3>
                <p className="pr2-line">
                  {[
                    prPositionName(focus.position || getPlayerPosition(focus)),
                    focus.age != null ? `Age ${focus.age}` : null,
                    prLeague(focus),
                  ].filter(Boolean).join(" · ")}
                </p>
                {prTier(pot, focus.position || getPlayerPosition(focus)) ? (
                  <span className="pr2-stamp">{prTier(pot, focus.position || getPlayerPosition(focus))}</span>
                ) : null}
              </div>
              <div className="pr2-pot" aria-label="Current and ceiling">
                <div>
                  <small>Now</small>
                  <strong>{ovr ?? "—"}</strong>
                </div>
                <i aria-hidden="true" />
                <div className="is-ceiling">
                  <small>Ceiling</small>
                  <strong>{pot != null ? Math.round(Number(pot)) : "—"}</strong>
                </div>
                <div className="pr2-pot__bar" aria-hidden="true">
                  <span className="is-now" style={{ width: `${Math.max(4, Math.min(100, ((Number(ovr) || 0) - 40) / 0.59))}%` }} />
                  <span className="is-room" style={{ width: `${Math.max(0, Math.min(100, ((Number(pot) || 0) - (Number(ovr) || 0)) / 0.59))}%` }} />
                </div>
              </div>
              <div className={`pr2-rights${prDeadlineUrgent(focus, seasonYear) ? " is-urgent" : ""}`}>
                <div>
                  <small>Rights held through</small>
                  <strong>{focus.rights_through ?? "—"}</strong>
                </div>
                {focus.rights_signing_deadline ? (
                  <div>
                    <small>Sign by</small>
                    <strong>{prDate(focus.rights_signing_deadline)}</strong>
                    <em>{prDeadlineUrgent(focus, seasonYear) ? "or lose him" : "no rush yet"}</em>
                  </div>
                ) : null}
              </div>
            </header>

            <PrStatStrip focus={focus} seasonYear={seasonYear} />

            <div className="pr2-body">
              {/* ── the choice ── */}
              <section className="pr2-choose" aria-label="Your decision">
                {sectionPackages("sign").length ? (
                  <>
                    <h4 className="pr2-h">Sign him to an entry-level deal</h4>
                    <div className="pr2-elcs" role="radiogroup" aria-label="Entry-level contracts">
                      {sectionPackages("sign").map((pkg) => {
                        const on = selectedPackage && pkg.packageId === selectedPackage.packageId;
                        return (
                          <button
                            key={pkg.packageId}
                            type="button"
                            role="radio"
                            aria-checked={Boolean(on)}
                            disabled={Boolean(pkg.disabled) || busy}
                            className={`pr2-elc${on ? " is-on" : ""}${pkg.recommended ? " is-rec" : ""}`}
                            title={pkg.disabled ? pkg.action?.blocked_reason || pkg.blurb : pkg.blurb}
                            onClick={() => {
                              if (pkg.disabled) return;
                              setSelectedPackageId(pkg.packageId);
                              setError("");
                              setFeedback("");
                            }}
                          >
                            {pkg.recommended ? <span className="pr2-elc__rec">Recommended</span> : null}
                            <strong className="pr2-elc__name">{pkg.title}</strong>
                            <span className="pr2-elc__bonus">
                              <small>Signing bonus</small>
                              <b>{pkg.signingBonusDisplay || "$0"}</b>
                            </span>
                            <span className="pr2-elc__terms">
                              {[pkg.termYears != null ? `${pkg.termYears} years` : null, pkg.aavDisplay ? `${pkg.aavDisplay} cap hit` : null]
                                .filter(Boolean)
                                .join(" · ")}
                            </span>
                          </button>
                        );
                      })}
                    </div>
                  </>
                ) : null}

                {sectionPackages("development").length || sectionPackages("rights").length ? (
                  <>
                    <h4 className="pr2-h">Or don't sign him yet</h4>
                    <div className="pr2-paths" role="radiogroup" aria-label="Other decisions">
                      {[...sectionPackages("development"), ...sectionPackages("rights")].map((pkg) => {
                        const on = selectedPackage && pkg.packageId === selectedPackage.packageId;
                        return (
                          <button
                            key={pkg.packageId}
                            type="button"
                            role="radio"
                            aria-checked={Boolean(on)}
                            disabled={Boolean(pkg.disabled) || busy}
                            className={`pr2-path${on ? " is-on" : ""}${pkg.actionId === "allow_expire" ? " is-danger" : ""}`}
                            onClick={() => {
                              if (pkg.disabled) return;
                              setSelectedPackageId(pkg.packageId);
                              setError("");
                              setFeedback("");
                            }}
                          >
                            <strong>{pkg.title}</strong>
                            <small>{pkg.disabled ? pkg.action?.blocked_reason || pkg.blurb : prPathBlurb(pkg)}</small>
                          </button>
                        );
                      })}
                    </div>
                  </>
                ) : null}

              </section>

              {/* ── the offer: meter sits on top of the controls that move it ── */}
              <aside className="pr2-offer" aria-label="Offer">
                {isSigning ? (
                  <>
                    <div className={`pr2-meter tone-${prMeterTone(acceptance?.acceptance_pct)}`} aria-label="Chance he signs">
                      <div className="pr2-meter__top">
                        <strong>{acceptance?.acceptance_pct != null ? `${Math.round(acceptance.acceptance_pct)}%` : "—"}</strong>
                        <span>
                          <b>Chance he signs</b>
                          <small>{acceptance?.outlook_label || "Bonus money and a clear path raise it"}</small>
                        </span>
                      </div>
                      <div className="pr2-meter__track">
                        <i style={{ width: `${Math.max(3, Math.min(100, Number(acceptance?.acceptance_pct) || 0))}%` }} />
                        <span style={{ left: "50%" }} aria-hidden="true" />
                        <span style={{ left: "75%" }} aria-hidden="true" />
                      </div>
                    </div>

                    <div className="pr2-field">
                      <div className="pr2-field__head">
                        <span>Signing bonus</span>
                        <strong>{offer?.signing_bonus_display || selectedPackage?.signingBonusDisplay || "$0"}</strong>
                      </div>
                      <input
                        type="range"
                        min={0}
                        max={sbMax}
                        step={0.005}
                        value={Math.min(sbMax, Number(elcBonus.sb ?? offer?.signing_bonus_total_m ?? prMoneyM(selectedPackage?.signingBonusDisplay) ?? 0))}
                        onChange={(e) => setElcBonus((b) => ({ ...b, sb: Number(e.target.value) }))}
                        disabled={busy}
                        aria-label="Signing bonus"
                      />
                      <div className="pr2-field__scale"><span>$0</span><span>{prMoneyLabel(sbMax)} max</span></div>
                    </div>
                    <div className="pr2-field">
                      <div className="pr2-field__head">
                        <span>Performance bonuses</span>
                        <strong>{offer?.schedule_a_display || selectedPackage?.scheduleA || "$0"}</strong>
                      </div>
                      <input
                        type="range"
                        min={0}
                        max={saMax}
                        step={0.005}
                        value={Math.min(saMax, Number(elcBonus.sa ?? offer?.schedule_a_bonus_m ?? prMoneyM(selectedPackage?.scheduleA) ?? 0))}
                        onChange={(e) => setElcBonus((b) => ({ ...b, sa: Number(e.target.value) }))}
                        disabled={busy}
                        aria-label="Performance bonuses"
                      />
                      <div className="pr2-field__scale"><span>$0</span><span>{prMoneyLabel(saMax)} max</span></div>
                    </div>
                    <p className="pr2-hint">
                      More bonus money raises his chance of signing. Performance bonuses only count against the cap if he earns them
                      {preview?.cap_preview?.bonus_exposure_m != null
                        ? ` (up to $${Math.round(Number(preview.cap_preview.bonus_exposure_m) * 1000)}K this season).`
                        : "."}
                    </p>

                    {assignmentOptions.length ? (
                      <label className="pr2-assign">
                        <span>Where he plays</span>
                        <select
                          value={effectiveAssignmentPlan || ""}
                          onChange={(e) => setAssignmentPlanOverride(e.target.value)}
                          disabled={busy}
                        >
                          {assignmentOptions.map((opt) => (
                            <option key={opt.id} value={opt.id} disabled={!opt.enabled}>
                              {prLeague({ current_league: opt.label }) || opt.label}
                              {!opt.enabled && opt.blocked_reason ? ` (${opt.blocked_reason})` : ""}
                            </option>
                          ))}
                        </select>
                      </label>
                    ) : null}
                  </>
                ) : (
                  <div className="pr2-decision">
                    <small>Your decision</small>
                    <strong>{selectedPackage?.title || "Pick an option"}</strong>
                    <p>{selectedPackage ? prPathBlurb(selectedPackage) : ""}</p>
                  </div>
                )}

                <dl className="pr2-sum">
                  <div>
                    <dt>Cap hit</dt>
                    <dd>{isSigning ? preview?.signing_result?.cap_impact_display || offer?.aav_display || "—" : "No change"}</dd>
                  </div>
                  <div>
                    <dt>Contracts</dt>
                    <dd>
                      {slotPreview
                        ? isSigning
                          ? `${slotPreview.contract_slots_used} → ${slotPreview.after_signing} / ${slotPreview.contract_slots_limit}`
                          : `${slotPreview.contract_slots_used} / ${slotPreview.contract_slots_limit}`
                        : slots.used != null
                          ? `${slots.used} / ${slots.limit}`
                          : payload?.contracts || "—"}
                    </dd>
                  </div>
                  {isSigning && signingResult ? (
                    <div>
                      <dt>Plays in</dt>
                      <dd>{prLeague({ current_league: humanizeLabel(signingResult.assignment) }) || humanizeLabel(signingResult.assignment)}</dd>
                    </div>
                  ) : null}
                </dl>

                {error ? <p className="pr2-error" role="alert">{error}</p> : null}
                {feedback ? <p className="pr2-ok">{feedback}</p> : null}
                <button
                  type="button"
                  className="nhlcal-advance-button pr2-primary"
                  disabled={busy || !selectedPackage || selectedPackage.disabled}
                  onClick={applyDecision}
                >
                  {applyLabel}
                </button>
              </aside>
            </div>
          </div>
        ) : (
          <div className={`${prefix}-workspace pr2`}>
            <p className="pr2-empty">No unsigned prospects on file. Continue to Re-Sign.</p>
          </div>
        )
      }
      railContent={
        sortedProspects.length ? (
          sortedProspects.map((p, i) => {
            const id = String(p.player_id || i);
            const active = String(p.player_id || "") === String(selectedId);
            const rowOvr = p.overall != null ? p.overall : null;
            const rowPos = p.position || getPlayerPosition(p) || "—";
            const urgent = prDeadlineUrgent(p, seasonYear);
            return (
              <button
                key={id}
                type="button"
                className={`pr2-row${active ? " is-active" : ""}${urgent ? " is-urgent" : ""}`}
                ref={(node) => {
                  if (p.player_id != null) railItemRefs.current[String(p.player_id)] = node;
                }}
                onClick={() => setSelectedId(String(p.player_id))}
                onKeyDown={(e) => onRailKeyDown(e, p.player_id)}
                aria-pressed={active}
              >
                <span className="pr2-row__pos">{rowPos}</span>
                <span className="pr2-row__who">
                  <strong>{p.name || getPlayerName(p)}</strong>
                  <small>
                    {[p.age != null ? `Age ${p.age}` : null, (p.rights_through || p.rights_expiry_year) ? `Rights ${p.rights_through || p.rights_expiry_year}` : null]
                      .filter(Boolean)
                      .join(" · ")}
                  </small>
                </span>
                <span className="pr2-row__nums">
                  <b>{rowOvr ?? "—"}</b>
                  <i>→</i>
                  <b className={`is-pot tier-${prTierKey(p.potential)}`}>{p.potential ?? "—"}</b>
                </span>
              </button>
            );
          })
        ) : (
          <p className="pr2-empty">No unsigned prospects</p>
        )
      }
    />
    </>
  );
}
