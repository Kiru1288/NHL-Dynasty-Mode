import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  advanceContractNegotiationDay,
  evaluateContractOffer,
  reSignContract,
  runNegotiationMeeting,
} from "../../services/franchiseService";
import PlayerHeadshot from "../PlayerHeadshot";
import { ensurePlayerHeadshotFields } from "../../utils/playerHeadshots";
import {
  computeOfferCapHitM,
  estimateOfferInterestM,
  interestMeterTone,
  maxNegotiationOfferAavM,
  projectNegotiationCap,
  resignInterestLabel,
} from "../../utils/contractNegotiation";
import {
  agentDifficultyTone,
  resolveAgentDealDifficulty,
} from "../../utils/playerAgentDisplay";
import NegotiationMeetingPanel, { InterestFactors } from "./NegotiationMeetingPanel";
import { NegotiationTranscript, offerLine, openingLines, replyLine } from "./NegotiationRoom";
import { NegotiationScoutCard, NegotiationTactics } from "./NegotiationExtras";

function safeNum(v, fallback = 0) {
  const n = Number(v);
  return Number.isFinite(n) ? n : fallback;
}

function formatMoneyM(v) {
  const n = safeNum(v, NaN);
  if (!Number.isFinite(n)) return "—";
  return `$${n.toFixed(2)}M`;
}

function safeText(v, fallback) {
  const s = v == null ? "" : String(v).trim();
  return s || fallback;
}

/** Map a clause word ("NMC", "NTC", "M-NTC") to the room's controls. */
function clauseControls(word) {
  const w = String(word || "").toUpperCase();
  if (w === "NMC") return { nmc: true, ntc: "NONE" };
  if (w === "M-NTC" || w === "MNTC" || w === "MODIFIED") return { nmc: false, ntc: "MODIFIED" };
  if (w === "NTC" || w === "FULL") return { nmc: false, ntc: "FULL" };
  return { nmc: false, ntc: "NONE" };
}

function defaultAsk(row) {
  const ext = row?.extension_estimate || {};
  const aav =
    safeNum(row?.player_ask_aav_m, NaN) ||
    safeNum(ext.likelyAav, NaN) ||
    safeNum(row?.aav_m, NaN) * 1.05 ||
    1.0;
  const years =
    safeNum(row?.requested_term, NaN) ||
    safeNum(ext.likelyTerm, NaN) ||
    safeNum(row?.extension_years_remaining, NaN) ||
    3;
  return { aav, years: Math.max(1, Math.round(years)) };
}

function readEvaluation(response) {
  if (!response) {
    return {
      interest: NaN,
      acceptCut: NaN,
      accepted: null,
      agentMood: "",
      feedback: "",
      projectedAfter: null,
      projectedNext: null,
      status: "",
    };
  }
  const ev = response?.evaluation || {};
  const pr = response?.player_response || {};
  return {
    interest: safeNum(ev.interest ?? pr.interest, NaN),
    acceptCut: safeNum(ev.accept_cut ?? pr.accept_cut, NaN),
    agentMood: pr.agent_mood || ev.agent_mood || "",
    feedback: pr.feedback || ev.reason || response?.reason || "",
    projectedAfter: ev.projected_cap_after_m ?? pr.projected_cap_after_m,
    projectedNext: ev.projected_cap_space_next_season_m,
    status: response?.status || pr.status || "",
    wantAavM: safeNum(ev.want_aav_m ?? pr.want_aav_m, NaN),
    wantYears: safeNum(ev.want_years ?? pr.want_years, NaN),
    stayInterest: safeNum(ev.stay_interest ?? pr.stay_interest, NaN),
    preferredClause: ev.preferred_clause || pr.preferred_clause || "",
    securityPref: safeNum(ev.security_pref ?? pr.security_pref, NaN),
    accepted: typeof (ev.accepted ?? pr.accepted) === "boolean" ? Boolean(ev.accepted ?? pr.accepted) : null,
  };
}

function normalizeNegoStatus(response) {
  const raw = response?.status || response?.player_response?.status || "";
  return String(raw || "").toLowerCase();
}

function extractCounter(response) {
  const pr = response?.player_response || {};
  const co = response?.evaluation?.counter_offer || {};
  const aav = pr.counter_cap_hit ?? co.aav_m ?? co.cap_hit_m;
  const years = pr.counter_term ?? co.years;
  if (aav == null || years == null) return null;
  const mode = String(pr.ntc_mode || co.ntc_mode || "").toUpperCase();
  return {
    aav_m: Number(aav),
    years: Number(years),
    ntc: Boolean(pr.counter_ntc ?? co.ntc),
    nmc: Boolean(pr.counter_nmc ?? co.nmc),
    ntc_mode: mode || (pr.counter_ntc || co.ntc ? "FULL" : "NONE"),
    signing_bonus_m: safeNum(pr.counter_signing_bonus_m ?? co.signing_bonus_m, 0),
  };
}

function agentStatusLabel(status) {
  const s = String(status || "").toLowerCase();
  if (s === "countered") return "Counter";
  if (s === "rejected") return "Declined";
  if (s === "pending") return "Considering";
  if (s === "accepted") return "Accepted";
  if (s === "evaluated") return "Read";
  return s ? s.replace(/_/g, " ") : "Agent";
}

export default function CapContractNegotiation({
  row,
  capSnapshot = {},
  nextYearProjection = {},
  signingBonusElig = {},
  seasonLabel = "",
  busy,
  onBusy,
  onResult,
  onBack,
  contractTypes = [],
  backLabel = "Back to contract",
}) {
  // Optional contract categories (re-sign phase: one-way / two-way / ...).
  const legalTypes = (Array.isArray(contractTypes) ? contractTypes : []).filter((t) => t && t.enabled !== false);
  const ask = useMemo(() => defaultAsk(row), [row]);
  const [offerAav, setOfferAav] = useState(String(ask.aav));
  const [offerYears, setOfferYears] = useState(String(ask.years));
  const rowClause = clauseControls(row?.clause_ask || (row?.clause_label && row.clause_label !== "None" ? row.clause_label : ""));
  const [offerNtcMode, setOfferNtcMode] = useState(rowClause.ntc);
  const [offerNmc, setOfferNmc] = useState(rowClause.nmc);
  // The room opens on what he actually wants. Until the GM touches a control, the first
  // read from the agent (his price for this club, term and protection) replaces the
  // opening numbers, so the first offer on the table is never an accidental lowball.
  const touchedRef = useRef(false);
  const snappedRef = useRef(false);
  const [offerBonus, setOfferBonus] = useState("0");
  const [offerType, setOfferType] = useState("");
  const [nhlRoster, setNhlRoster] = useState(false);
  const [response, setResponse] = useState(null);
  const [localError, setLocalError] = useState("");
  const [previewPending, setPreviewPending] = useState(false);
  const [previewOfferKey, setPreviewOfferKey] = useState("");
  const [responseSource, setResponseSource] = useState(null);
  const [dialogue, setDialogue] = useState([]);
  const [hometownBusy, setHometownBusy] = useState(false);
  // Set the moment a deal is signed, so the room always says so before it closes.
  const [signedDeal, setSignedDeal] = useState(null);
  const [sideTab, setSideTab] = useState("agent");
  const previewSeqRef = useRef(0);

  const announceSigned = useCallback((result, terms = {}) => {
    const entry = Array.isArray(result?.signed)
      ? result.signed.find((s) => String(s?.player_id) === String(row?.player_id || row?.id || ""))
      : null;
    const aav = terms.aav_m ?? result?.aav_m ?? result?.contract?.aav_m ?? result?.final_cap_hit ?? entry?.aav_m;
    const years = terms.years ?? result?.years ?? result?.contract?.years ?? result?.final_term ?? entry?.years;
    setSignedDeal({
      name: safeText(row?.name, "The player"),
      aav: aav != null && Number.isFinite(Number(aav)) ? Number(aav) : null,
      years: years != null && Number.isFinite(Number(years)) ? Number(years) : null,
      message: typeof result?.message === "string" ? result.message : "",
    });
  }, [row]);

  useEffect(() => {
    setOfferAav(String(ask.aav));
    setOfferYears(String(ask.years));
    {
      const c = clauseControls(row?.clause_ask || (row?.clause_label && row.clause_label !== "None" ? row.clause_label : ""));
      setOfferNtcMode(c.ntc);
      setOfferNmc(c.nmc);
    }
    touchedRef.current = false;
    snappedRef.current = false;
    setOfferBonus("0");
    setOfferType("");
    setNhlRoster(false);
    setResponse(null);
    setPreviewOfferKey("");
    setResponseSource(null);
    setLocalError("");
    setDialogue([]);
  }, [row?.player_id, row?.id, ask.aav, ask.years]);

  // The signed banner outlives the row refresh that follows a signing; only a different player clears it.
  useEffect(() => {
    setSignedDeal(null);
  }, [row?.player_id, row?.id]);

  const offerAavNum = safeNum(offerAav, ask.aav);
  const offerYearsNum = Math.min(
    Math.max(1, Number(signingBonusElig?.max_term_own || 7)),
    Math.max(1, safeNum(offerYears, ask.years))
  );
  const maxTerm = Math.max(1, Number(signingBonusElig?.max_term_own || 7));
  const termOptions = Array.from({ length: maxTerm }, (_, i) => i + 1);
  const bonusAllowed = Boolean(signingBonusElig?.eligible);
  const bonusMaxPct = bonusAllowed ? Number(signingBonusElig?.max_bonus_pct || 0) : 0;
  const bonusMaxM = Math.max(0, Math.floor(offerAavNum * Math.min(offerYearsNum, maxTerm) * bonusMaxPct * 40) / 40);
  // Never send more bonus than the rules allow (the slider clamps, the draft value must too).
  const offerBonusNum = Math.min(bonusMaxM, Math.max(0, safeNum(offerBonus, 0)));
  const offerCapHitNum = computeOfferCapHitM(offerAavNum, offerYearsNum, offerBonusNum);
  const clauseAsk =
    response?.evaluation?.preferred_clause ||
    row?.clause_ask ||
    (row?.clause_label && row.clause_label !== "None" ? row.clause_label : "");

  const capProj = useMemo(
    () =>
      projectNegotiationCap({
        capSnapshot,
        nextYearProjection,
        playerRow: row,
        offerCapHitM: offerCapHitNum,
      }),
    [capSnapshot, nextYearProjection, row, offerCapHitNum],
  );

  const preferredType = legalTypes.find((t) => t.id === row?.default_contract_type);
  const contractCategory = offerType || (preferredType ? preferredType.id : legalTypes[0] ? legalTypes[0].id : "");
  const offerKey = `${offerAavNum.toFixed(3)}|${offerYearsNum}|${offerNtcMode}|${offerNmc ? 1 : 0}|${offerBonusNum.toFixed(3)}|${contractCategory}|${nhlRoster ? 1 : 0}`;
  const evalSnap = readEvaluation(response);
  const negoStatus = normalizeNegoStatus(response);
  const isSubmitTurn = responseSource === "submit" && negoStatus && negoStatus !== "evaluated";
  const previewFresh = Boolean(response && previewOfferKey === offerKey && !isSubmitTurn);
  const offerStale = Boolean(
    response && previewOfferKey && previewOfferKey !== offerKey && responseSource !== "submit",
  );
  const negotiationRound = safeNum(response?.negotiation?.current_round, 0);
  const counterTerms = useMemo(() => extractCounter(response), [response]);

  const wantAavM = Number.isFinite(evalSnap.wantAavM) ? evalSnap.wantAavM : ask.aav;
  const wantYears = Number.isFinite(evalSnap.wantYears) ? evalSnap.wantYears : ask.years;
  const preferredClause = evalSnap.preferredClause || clauseAsk || "None";
  const localInterest = useMemo(
    () =>
      estimateOfferInterestM({
        offerAavM: offerAavNum,
        wantAavM,
        offerYears: offerYearsNum,
        wantYears,
        stayInterest: evalSnap.stayInterest,
        signingBonusM: offerBonusNum,
        totalValueM: offerAavNum * offerYearsNum,
        preferredClause,
        ntcMode: offerNtcMode,
        nmc: offerNmc,
        securityPref: Number.isFinite(evalSnap.securityPref) ? evalSnap.securityPref : 0.55,
        ovr: row?.overall ?? row?.ovr,
      }),
    [
      offerAavNum,
      wantAavM,
      offerYearsNum,
      wantYears,
      evalSnap.stayInterest,
      offerBonusNum,
      preferredClause,
      offerNtcMode,
      offerNmc,
      evalSnap.securityPref,
      row?.overall,
      row?.ovr,
    ],
  );
  const negoInterest =
    Number.isFinite(evalSnap.interest) && !offerStale && !previewPending
      ? evalSnap.interest
      : localInterest;
  const acceptCut = Number.isFinite(evalSnap.acceptCut) ? evalSnap.acceptCut : 62;

  const projectedAfter = capProj.projectedAfterM;
  const projectedNext = capProj.projectedNextSeasonM;
  const inSeasonCap = Boolean(capProj.inSeasonCap || capSnapshot?.in_season_cap);

  const agent = row?.agent || row?.contract?.agent || {};
  const agentName = agent.name || "Player agent";
  const agentAgency = agent.agency || "";
  const agentStyle = agent.style_label || agent.style || "";
  const agentDiff = resolveAgentDealDifficulty(agent);
  const player = ensurePlayerHeadshotFields(row);

  const sliderMax = useMemo(
    () =>
      maxNegotiationOfferAavM({
        capSnapshot,
        nextYearProjection,
        playerRow: row,
        cbaMaxSalaryM: signingBonusElig?.max_salary_m,
      }),
    [capSnapshot, nextYearProjection, row, signingBonusElig?.max_salary_m],
  );
  const sliderMin = 0.775;

  const buildPayload = useCallback(
    () => ({
      player_id: row.player_id || row.id,
      aav_m: offerAavNum,
      years: offerYearsNum,
      context: "re_sign",
      ntc: offerNtcMode === "FULL" || offerNtcMode === "MODIFIED",
      ntc_mode: offerNtcMode,
      m_ntc: offerNtcMode === "MODIFIED",
      nmc: offerNmc,
      signing_bonus_m: offerBonusNum,
      ...(contractCategory
        ? {
            contract_category: contractCategory,
            two_way: contractCategory === "nhl_two_way",
            contract_type: String(contractCategory).startsWith("nhl") ? undefined : contractCategory,
          }
        : {}),
      nhl_roster: nhlRoster,
      nhl_only: nhlRoster,
    }),
    [row, offerAavNum, offerYearsNum, offerNtcMode, offerNmc, offerBonusNum, contractCategory, nhlRoster],
  );

  const currentOfferWords = useCallback(
    () => ({
      aav: offerAavNum,
      years: offerYearsNum,
      clause: offerNmc ? "NMC" : offerNtcMode === "FULL" ? "no-trade clause" : offerNtcMode === "MODIFIED" ? "modified no-trade" : "",
      bonus: offerBonusNum,
    }),
    [offerAavNum, offerYearsNum, offerNmc, offerNtcMode, offerBonusNum],
  );

  const opening = useMemo(
    () =>
      openingLines({
        kind: "re_sign",
        playerName: safeText(row?.name, "the player"),
        agentName,
        agentStyle,
        difficulty: agentDiff.tier,
        askAav: ask.aav,
        askYears: ask.years,
        clause: clauseAsk,
        interest: resignInterestLabel(row),
        age: row?.age ?? null,
        ovr: row?.overall ?? row?.ovr ?? null,
        acceptCut: 62,
      }),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [row?.player_id, row?.id, ask.aav, ask.years, agentName],
  );

  const runPreview = useCallback(async () => {
    if (!row?.player_id && !row?.id) return;
    if (previewPending) return;
    const seq = previewSeqRef.current + 1;
    previewSeqRef.current = seq;
    setPreviewPending(true);
    setLocalError("");
    try {
      const result = await evaluateContractOffer(buildPayload());
      if (previewSeqRef.current !== seq) return;
      setResponse(result);
      setResponseSource("preview");
      setPreviewOfferKey(offerKey);
      const spoken = replyLine(result, { fallback: "Let me think about that one." });
      setDialogue((prev) => [
        ...prev,
        { who: "you", name: "You", text: `${offerLine(currentOfferWords())} Where does that land?` },
        { who: "agent", name: agentName, text: spoken },
       ].slice(-40));
      if (!result?.ok && result?.reason) setLocalError(result.reason);
    } catch (e) {
      if (previewSeqRef.current === seq) {
        setLocalError(String(e?.message || "Could not reach agent"));
      }
    } finally {
      if (previewSeqRef.current === seq) {
        setPreviewPending(false);
      }
    }
  }, [row, buildPayload, previewPending, offerKey, currentOfferWords, agentName]);

  const runPreviewQuiet = useCallback(async () => {
    if (!row?.player_id && !row?.id) return;
    try {
      const result = await evaluateContractOffer(buildPayload());
      setResponse(result);
      setResponseSource("preview");
      setPreviewOfferKey(offerKey);
    } catch {
      /* the meter refreshes on the next change */
    }
  }, [row, buildPayload, offerKey]);

  const askHometownDiscount = useCallback(async () => {
    const playerId = row?.player_id || row?.id;
    if (!playerId || hometownBusy) return;
    setHometownBusy(true);
    setLocalError("");
    try {
      const res = await runNegotiationMeeting(playerId, "hometown", "");
      const line = res?.message || res?.reason || "He didn't answer.";
      setDialogue((prev) => [
        ...prev,
        { who: "you", name: "You", text: "He grew up near here. Any chance he'd give us a hometown break?" },
        { who: "agent", name: agentName, text: String(line) },
       ].slice(-40));
      if (!res?.ok && res?.reason) setLocalError(res.reason);
      if (res?.ok) {
        const preview = await evaluateContractOffer(buildPayload());
        setResponse(preview);
        setResponseSource("preview");
        setPreviewOfferKey(offerKey);
      }
    } catch (e) {
      setLocalError(String(e?.message || "Could not ask for a hometown discount"));
    } finally {
      setHometownBusy(false);
    }
  }, [row, hometownBusy, buildPayload, offerKey, agentName]);

  useEffect(() => {
    if (!row?.player_id && !row?.id) return undefined;
    if (busy || signedDeal) return undefined;
    let cancelled = false;
    const t = window.setTimeout(async () => {
      const seq = previewSeqRef.current + 1;
      previewSeqRef.current = seq;
      setPreviewPending(true);
      setLocalError("");
      try {
        const result = await evaluateContractOffer(buildPayload());
        if (cancelled || previewSeqRef.current !== seq) return;
        if (!snappedRef.current && !touchedRef.current) {
          snappedRef.current = true;
          const ev = result?.evaluation || {};
          const pr = result?.player_response || {};
          const price = safeNum(ev.team_ask_aav_m ?? pr.team_ask_aav_m ?? ev.want_aav_m ?? pr.want_aav_m, NaN);
          const term = safeNum(ev.want_years ?? pr.want_years, NaN);
          const clause = clauseControls(ev.preferred_clause || pr.preferred_clause || "");
          const moved =
            (Number.isFinite(price) && Math.abs(price - offerAavNum) >= 0.01)
            || (Number.isFinite(term) && Math.round(term) !== offerYearsNum)
            || clause.nmc !== offerNmc || clause.ntc !== offerNtcMode;
          if (moved) {
            // Re-open on his real terms; the next read evaluates those.
            if (Number.isFinite(price)) setOfferAav(price.toFixed(3));
            if (Number.isFinite(term)) setOfferYears(String(Math.max(1, Math.round(term))));
            setOfferNmc(clause.nmc);
            setOfferNtcMode(clause.ntc);
            return;
          }
        }
        setResponse(result);
        setResponseSource("preview");
        setPreviewOfferKey(offerKey);
        if (!result?.ok && result?.reason) setLocalError(result.reason);
      } catch (e) {
        if (!cancelled && previewSeqRef.current === seq) {
          setLocalError(String(e?.message || "Could not reach agent"));
        }
      } finally {
        if (!cancelled && previewSeqRef.current === seq) {
          setPreviewPending(false);
        }
      }
    }, 320);
    return () => {
      cancelled = true;
      window.clearTimeout(t);
    };
  }, [row?.player_id, row?.id, offerKey, busy, buildPayload, signedDeal]);

  const applyCounterToSliders = useCallback((counter) => {
    if (!counter) return;
    touchedRef.current = true;
    setOfferAav(String(counter.aav_m));
    setOfferYears(String(counter.years));
    if (counter.nmc) {
      setOfferNmc(true);
      setOfferNtcMode("NONE");
    } else if (counter.ntc_mode === "MODIFIED") {
      setOfferNmc(false);
      setOfferNtcMode("MODIFIED");
    } else if (counter.ntc_mode === "FULL" || counter.ntc) {
      setOfferNmc(false);
      setOfferNtcMode("FULL");
    }
    if (counter.signing_bonus_m > 0) {
      setOfferBonus(String(counter.signing_bonus_m));
    }
    setResponseSource(null);
    setPreviewOfferKey("");
  }, []);

  const runSubmit = async () => {
    if (!row?.player_id && !row?.id) return;
    onBusy?.(true);
    setLocalError("");
    try {
      const said = { who: "you", name: "You", text: offerLine(currentOfferWords()) };
      const result = await reSignContract(buildPayload());
      setResponse(result);
      setResponseSource("submit");
      setPreviewOfferKey(offerKey);
      setDialogue((prev) => [
        ...prev,
        said,
        { who: "agent", name: agentName, text: replyLine(result, { counter: extractCounter(result), fallback: "We'll get back to you." }) },
       ].slice(-40));
      const st = normalizeNegoStatus(result);
      if (result?.ok && st === "accepted") announceSigned(result, { aav_m: offerAavNum, years: offerYearsNum });
      onResult?.(result, { preview: false });
      if (!result?.ok && result?.reason && st !== "countered" && st !== "rejected") {
        setLocalError(result.reason);
      }
    } catch (e) {
      setLocalError(String(e?.message || "Offer failed"));
    } finally {
      onBusy?.(false);
    }
  };

  const signAtCounter = async () => {
    const counter = counterTerms || extractCounter(response);
    if (!counter) return;
    applyCounterToSliders(counter);
    onBusy?.(true);
    setLocalError("");
    try {
      const result = await reSignContract({
        ...buildPayload(),
        aav_m: counter.aav_m,
        years: counter.years,
        ntc: counter.ntc_mode === "FULL" || counter.ntc_mode === "MODIFIED",
        ntc_mode: counter.ntc_mode,
        m_ntc: counter.ntc_mode === "MODIFIED",
        nmc: counter.nmc,
        signing_bonus_m: counter.signing_bonus_m,
        force: true,
      });
      setResponse(result);
      setResponseSource("submit");
      setDialogue((prev) => [
        ...prev,
        { who: "you", name: "You", text: `Fine. ${formatMoneyM(counter.aav_m)} for ${counter.years}. Let's sign it.` },
        { who: "agent", name: agentName, text: replyLine(result, { fallback: "Pleasure doing business." }) },
       ].slice(-40));
      if (result?.ok && normalizeNegoStatus(result) === "accepted") {
        announceSigned(result, { aav_m: counter.aav_m, years: counter.years });
      }
      onResult?.(result, { preview: false });
      if (!result?.ok && result?.reason) setLocalError(result.reason);
    } catch (e) {
      setLocalError(String(e?.message || "Could not accept counter"));
    } finally {
      onBusy?.(false);
    }
  };

  const runSimNegotiationDay = async () => {
    onBusy?.(true);
    setLocalError("");
    try {
      const result = await advanceContractNegotiationDay(1);
      const pid = String(row.player_id || row.id || "");
      const signed = Array.isArray(result?.signed)
        ? result.signed.find((s) => String(s.player_id) === pid)
        : null;
      if (signed) {
        setDialogue((prev) => [...prev, { who: "note", text: "A day passes." }, { who: "agent", name: agentName, text: "He's in. Let's make it official." } ].slice(-40));
        announceSigned(result, { aav_m: signed.aav_m, years: signed.years });
        // Keep the signing's own terms; the day-advance payload's `signed` is a list, not a flag.
        onResult?.(
          { ...result, ok: true, status: "accepted", signed: true, aav_m: signed.aav_m, years: signed.years, player_id: pid },
          { preview: false, signed: true },
        );
        return;
      }
      const still = Array.isArray(result?.still_pending)
        ? result.still_pending.find((s) => String(s.player_id) === pid)
        : null;
      const held = still?.days_held ?? 0;
      setDialogue((prev) => [
        ...prev,
        { who: "note", text: "A day passes." },
        { who: "agent", name: agentName, text: held ? "Still talking it over with his family. Give us another day." : "Your offer's on the table. We'll call you." },
       ].slice(-40));
      const need = still?.resolve_days ?? safeNum(response?.player_response?.resolve_days, 2);
      setResponse((prev) => ({
        ...(prev || {}),
        ok: true,
        status: "pending",
        player_response: {
          ...(prev?.player_response || {}),
          status: "pending",
          feedback: held
            ? `Still reviewing — day ${held} of ${need} on the table`
            : "Offer is on the table — Sim Day to hear back",
          resolve_days: need,
        },
      }));
      setResponseSource("submit");
      onResult?.(result, { preview: false, simDay: true });
    } catch (e) {
      setLocalError(String(e?.message || "Could not advance negotiation day"));
    } finally {
      onBusy?.(false);
    }
  };

  const hasCounter = isSubmitTurn && negoStatus === "countered" && counterTerms;
  const isPending = isSubmitTurn && negoStatus === "pending";
  const isRejected = isSubmitTurn && negoStatus === "rejected";

  const interestDisplay = Number.isFinite(negoInterest) ? Math.round(negoInterest) : "—";
  const meterTone = Number.isFinite(negoInterest) ? interestMeterTone(negoInterest) : "mid";
  const meterWidth = Number.isFinite(negoInterest) ? negoInterest : 12;
  const willAccept = previewFresh && typeof evalSnap.accepted === "boolean"
    ? evalSnap.accepted
    : Number.isFinite(negoInterest) && negoInterest >= acceptCut;
  const askPct = sliderMax > sliderMin ? ((ask.aav - sliderMin) / (sliderMax - sliderMin)) * 100 : null;
  const offerVsAsk = offerAavNum - ask.aav;
  const ovr = row?.overall ?? row?.ovr ?? "—";

  // Two sides of one table: what they want (left) and what you put down (right).
  // One primary action at a time: sign the counter, sim the waiting day, or submit.
  const primary = hasCounter
    ? { label: `Sign at ${formatMoneyM(counterTerms.aav_m)} × ${counterTerms.years}`, run: signAtCounter }
    : isPending
      ? { label: "Sim a day for an answer", run: runSimNegotiationDay }
      : { label: isSubmitTurn && isRejected ? "Submit revised offer" : "Submit offer", run: runSubmit };

  const offerClause = offerNmc ? "NMC" : offerNtcMode === "FULL" ? "NTC" : offerNtcMode === "MODIFIED" ? "M-NTC" : "";

  const teamAskM = safeNum(response?.evaluation?.team_ask_aav_m ?? response?.player_response?.team_ask_aav_m, NaN);
  const askTarget = Number.isFinite(teamAskM) ? teamAskM : wantAavM;
  const gapM = offerAavNum - askTarget;
  const clampAav = (v) => Math.min(sliderMax, Math.max(sliderMin, v));
  const nudgeAav = (v) => {
    touchedRef.current = true;
    setOfferAav(clampAav(Math.round(v * 40) / 40).toFixed(3));
  };
  const matchAsk = () => {
    touchedRef.current = true;
    setOfferAav(clampAav(askTarget).toFixed(3));
    if (Number.isFinite(wantYears)) setOfferYears(String(Math.max(1, Math.round(wantYears))));
    const c = clauseControls(preferredClause);
    setOfferNmc(c.nmc);
    setOfferNtcMode(c.ntc);
  };
  const statusLine = previewPending
    ? "Checking with the agent…"
    : willAccept
      ? "He'd sign this"
      : `Needs ${Math.round(acceptCut)} to sign · you're at ${interestDisplay}`;
  const moreOpenDefault = offerBonusNum > 0 || nhlRoster || legalTypes.length > 1;

  // One question per area: who (header), where do we stand (scoreboard), what am I
  // offering (left), what are they saying / who is he (right tabs), what does it cost (cap strip).
  return (
    <div className="nd nd3">
      <header className="nd3-top">
        <button type="button" className="nd3-back" disabled={busy} onClick={onBack} aria-label={backLabel} title={backLabel}>
          ←
        </button>
        <div className="nd3-face">
          <PlayerHeadshot player={player} size="md" showFlag={false} preferPhoto />
        </div>
        <div className="nd3-who">
          <h3>{safeText(row?.name, "Player")}</h3>
          <p>{[safeText(row?.position, "—"), `${ovr} OVR`, row?.age ? `Age ${row.age}` : null, seasonLabel || null].filter(Boolean).join(" · ")}</p>
        </div>
        <div className="nd3-chips">
          <span className={`nd3-chip tone-${agentDifficultyTone(agentDiff.tier)}`} title={[agentName, agentAgency, agentStyle].filter(Boolean).join(" · ")}>
            <em>Agent</em>{agentName}{agentDiff.label ? <b>{agentDiff.label}</b> : null}
          </span>
          <span className="nd3-chip"><em>Wants to stay</em>{resignInterestLabel(row)}</span>
        </div>
      </header>

      <section className={`nd3-board tone-${meterTone}${willAccept ? " will-accept" : ""}`} aria-label="Where the deal stands">
        <div className="nd3-side-card is-them">
          <span>They want</span>
          <strong>{formatMoneyM(askTarget)}</strong>
          <em>{wantYears} {wantYears === 1 ? "yr" : "yrs"}{preferredClause && preferredClause !== "None" ? ` · ${preferredClause}` : ""}</em>
        </div>
        <div className="nd3-meter">
          <div className="nd3-meter__top">
            <b className="nd3-meter__num">{interestDisplay}</b>
            <span className="nd3-meter__status">{statusLine}</span>
            {response?.talks && response.talks.rounds_left != null ? (
              <em className="nd3-rounds" title="Rejected offers left before he ends talks">
                {Array.from({ length: 6 }, (_, i) => <i key={i} className={i < response.talks.rounds_left ? "is-on" : ""} />)}
              </em>
            ) : null}
          </div>
          <div className="nd3-meter__track">
            <i className="nd3-meter__fill" style={{ width: `${Math.max(4, Math.min(100, meterWidth))}%` }} />
            <i className="nd3-meter__mark" style={{ left: `${acceptCut}%` }} title="Accept line" />
          </div>
          <small>
            <span className={`nd3-gap ${Math.abs(gapM) < 0.005 ? "is-even" : gapM > 0 ? "is-up" : "is-down"}`}>
              {Math.abs(gapM) < 0.005 ? "Right at his ask" : `${formatMoneyM(Math.abs(gapM))} ${gapM > 0 ? "over" : "under"} his ask`}
            </span>
            {" · "}{previewPending || previewFresh ? "Agent's read" : "Live estimate"}
          </small>
        </div>
        <div className="nd3-side-card is-you">
          <span>You offer</span>
          <strong>{formatMoneyM(offerAavNum)}</strong>
          <em>{offerYearsNum} {offerYearsNum === 1 ? "yr" : "yrs"}{offerClause ? ` · ${offerClause}` : ""}</em>
        </div>
      </section>

      <div className="nd3-main">
        <section className="nd3-terms" aria-label="Your offer">
          <div className="nd3-field">
            <div className="nd3-field__head">
              <span>Cap hit per year</span>
              <div className="nd3-quick" role="group" aria-label="Quick adjust">
                <button type="button" disabled={busy} onClick={() => nudgeAav(offerAavNum * 0.95)}>−5%</button>
                <button type="button" className="is-match" disabled={busy} onClick={matchAsk}>Match ask</button>
                <button type="button" disabled={busy} onClick={() => nudgeAav(offerAavNum * 1.05)}>+5%</button>
              </div>
            </div>
            <div className="nd-range nd3-range">
              <input
                type="range"
                min={sliderMin}
                max={sliderMax}
                step="0.025"
                value={Math.min(sliderMax, Math.max(sliderMin, offerAavNum))}
                disabled={busy}
                aria-label="Offer cap hit"
                onChange={(e) => { touchedRef.current = true; setOfferAav(e.target.value); }}
              />
              {askPct != null && askPct >= 0 && askPct <= 100 ? (
                <i className="nd-range__ask" style={{ left: `${askPct}%` }} title={`Their ask ${formatMoneyM(ask.aav)}`} />
              ) : null}
            </div>
            <div className="nd3-scale">
              <span>{formatMoneyM(sliderMin)}</span>
              <span>▲ = his ask</span>
              <span>{formatMoneyM(sliderMax)}</span>
            </div>
            {Number.isFinite(teamAskM) && Number.isFinite(wantAavM) && teamAskM > wantAavM + 0.01 ? (
              <p className="nd2-teamprice">
                Asks {formatMoneyM(wantAavM)} around the league · <b>{formatMoneyM(teamAskM)} to sign here</b>
                {response?.evaluation?.team_premium_reason ? <em> ({response.evaluation.team_premium_reason})</em> : null}
              </p>
            ) : null}
          </div>

          <div className="nd3-field nd3-field--row">
            <span>Years</span>
            <div className="nd-seg" role="group" aria-label="Contract years">
              {termOptions.map((y) => (
                <button
                  key={y}
                  type="button"
                  className={`${offerYearsNum === y ? "is-active" : ""}${wantYears === y ? " is-want" : ""}`}
                  aria-pressed={offerYearsNum === y}
                  disabled={busy}
                  title={wantYears === y ? "His preferred term" : undefined}
                  onClick={() => { touchedRef.current = true; setOfferYears(String(y)); }}
                >
                  {y}
                </button>
              ))}
            </div>
          </div>

          <div className="nd3-field nd3-field--row">
            <span>Protection</span>
            <div className="nd-seg" role="group" aria-label="Contract clauses">
              {[
                ["NONE", "None"],
                ["FULL", "NTC"],
                ["MODIFIED", "M-NTC"],
              ].map(([mode, label]) => (
                <button
                  key={mode}
                  type="button"
                  className={offerNtcMode === mode && !offerNmc ? "is-active" : ""}
                  aria-pressed={offerNtcMode === mode && !offerNmc}
                  disabled={busy || offerNmc}
                  onClick={() => { touchedRef.current = true; setOfferNtcMode(mode); }}
                >
                  {label}
                  {label !== "None" && (preferredClause === label || clauseAsk === label) ? <em>wants</em> : null}
                </button>
              ))}
              <button
                type="button"
                className={offerNmc ? "is-active" : ""}
                aria-pressed={offerNmc}
                disabled={busy}
                onClick={() => {
                  touchedRef.current = true;
                  setOfferNmc((v) => {
                    const next = !v;
                    if (next) setOfferNtcMode("NONE");
                    return next;
                  });
                }}
              >
                NMC
                {preferredClause === "NMC" || clauseAsk === "NMC" ? <em>wants</em> : null}
              </button>
            </div>
          </div>

          <details className="nd3-more" open={moreOpenDefault || undefined}>
            <summary>
              More terms
              <small>
                {[
                  bonusAllowed ? (offerBonusNum > 0 ? `${formatMoneyM(offerBonusNum)} bonus` : "Signing bonus") : null,
                  legalTypes.length > 1 ? "Contract type" : null,
                  offerAavNum <= 1.15 ? "NHL roster" : null,
                ].filter(Boolean).join(" · ") || "Signing bonus"}
              </small>
            </summary>
            {legalTypes.length > 1 ? (
              <div className="nd3-field nd3-field--row">
                <span>Contract</span>
                <div className="nd-seg" role="group" aria-label="Contract type">
                  {legalTypes.map((t) => (
                    <button
                      key={t.id}
                      type="button"
                      className={contractCategory === t.id ? "is-active" : ""}
                      aria-pressed={contractCategory === t.id}
                      disabled={busy}
                      title={t.description || t.label}
                      onClick={() => setOfferType(t.id)}
                    >
                      {t.short || t.label}
                    </button>
                  ))}
                </div>
              </div>
            ) : null}
            {offerAavNum <= 1.15 ? (
              <label className="nd3-check">
                <input type="checkbox" checked={nhlRoster} disabled={busy} onChange={(e) => setNhlRoster(e.target.checked)} />
                <span>
                  <b>Keep him on the NHL roster.</b> Off: a deal at $1.15M or less reports to the AHL
                  (waiver-exempt and two-way deals go straight down; anyone else must clear waivers) and the cap hit is buried to $0.
                </span>
              </label>
            ) : null}
            <div className="nd3-field">
              <div className="nd3-field__head">
                <span>Signing bonus</span>
                <strong>{bonusAllowed ? formatMoneyM(offerBonusNum) : "Not available"}</strong>
              </div>
              {bonusAllowed ? (
                <>
                  <div className="nd-range">
                    <input
                      type="range"
                      min={0}
                      max={bonusMaxM}
                      step="0.025"
                      value={offerBonusNum}
                      disabled={busy}
                      aria-label="Signing bonus"
                      onChange={(e) => { touchedRef.current = true; setOfferBonus(e.target.value); }}
                    />
                  </div>
                  <p className="nd3-note">
                    Up to {formatMoneyM(bonusMaxM)} ({Math.round(bonusMaxPct * 100)}% of the deal)
                    {signingBonusElig?.cash_note ? ` · ${signingBonusElig.cash_note}` : ""}
                  </p>
                </>
              ) : (
                <p className="nd3-note">{signingBonusElig?.label || "Signing bonuses need club revenue of $155M or more."}</p>
              )}
            </div>
          </details>

          {isSubmitTurn ? (
            <div className={`nd3-verdict is-${negoStatus || "neutral"}`} role="status">
              <strong>
                {agentStatusLabel(negoStatus)}
                {negotiationRound > 0 ? ` · round ${negotiationRound}` : ""}
              </strong>
              {hasCounter ? (
                <p>
                  Counter: {formatMoneyM(counterTerms.aav_m)} × {counterTerms.years} {counterTerms.years === 1 ? "yr" : "yrs"}
                  {counterTerms.nmc ? " · NMC" : null}
                  {!counterTerms.nmc && counterTerms.ntc_mode === "FULL" ? " · NTC" : null}
                  {!counterTerms.nmc && counterTerms.ntc_mode === "MODIFIED" ? " · M-NTC" : null}
                  <button type="button" className="nd3-link" disabled={busy} onClick={() => applyCounterToSliders(counterTerms)}>
                    Put these on the table
                  </button>
                </p>
              ) : null}
              {isPending ? <p>They're comparing the market. Sim a day to hear back.</p> : null}
              {isRejected ? <p>Change the money, term or protection and try again.</p> : null}
            </div>
          ) : null}
          {offerStale ? <p className="nd3-note nd3-stale">Terms changed. Talk to the agent or submit for a fresh answer.</p> : null}
          {localError ? <p className="nd3-error" role="alert">{localError}</p> : null}

          <div className="nd3-actions">
            <button type="button" className="nd-btn nd-btn--primary nd3-primary" disabled={busy || previewPending} onClick={primary.run}>
              {primary.label}
            </button>
            <div className="nd3-secondary">
              <button type="button" disabled={busy || previewPending} onClick={runPreview}>
                {previewPending ? "Asking…" : "Talk to agent"}
              </button>
              <button type="button" disabled={busy || previewPending || hometownBusy} onClick={askHometownDiscount}>
                {hometownBusy ? "Asking…" : "Hometown discount?"}
              </button>
              {hasCounter || isPending ? (
                <button type="button" disabled={busy || previewPending} onClick={runSubmit}>
                  Submit my offer instead
                </button>
              ) : null}
            </div>
          </div>
        </section>

        <section className="nd3-panel" aria-label="Agent, player and tactics">
          <div className="nd3-tabs" role="tablist">
            {[
              ["agent", "Agent"],
              ["player", "Player"],
              ["tactics", "Tactics"],
            ].map(([key, label]) => (
              <button
                key={key}
                type="button"
                role="tab"
                aria-selected={sideTab === key}
                className={sideTab === key ? "is-on" : ""}
                onClick={() => setSideTab(key)}
              >
                {label}
                {key === "agent" && dialogue.length ? <small>{Math.min(99, dialogue.length)}</small> : null}
              </button>
            ))}
          </div>
          <div className="nd3-panel__body">
            {sideTab === "agent" ? (
              <NegotiationTranscript lines={[...opening, ...dialogue]} pending={previewPending && dialogue.length > 0} agentName={agentName} />
            ) : null}
            {sideTab === "player" ? (
              <>
                <NegotiationScoutCard playerId={row?.player_id || row?.id} fallback={row} />
                <dl className="nd3-facts">
                  {[
                    ["Current cap hit", row?.aav_m ?? row?.current_cap_hit ?? row?.previous_aav_m],
                    ["Status", row?.status_label || row?.contract_status || row?.expiry_status],
                    ["Potential", row?.potential],
                    ["Role", row?.role || row?.roster_role],
                  ]
                    .filter(([, v]) => v != null && v !== "")
                    .map(([k, v]) => (
                      <div key={k}>
                        <dt>{k}</dt>
                        <dd>{k === "Current cap hit" ? formatMoneyM(v) : String(v)}</dd>
                      </div>
                    ))}
                </dl>
                <InterestFactors
                  title="Why they'd stay"
                  factors={response?.evaluation?.interest_factors || row?.interest_factors}
                  fit={{
                    ...(response?.evaluation?.destination_fit || row?.destination_fit || {}),
                    fit_premium_pct: response?.evaluation?.fit_premium_pct,
                  }}
                />
              </>
            ) : null}
            {sideTab === "tactics" ? (
              <>
                <NegotiationTactics
                  playerId={row?.player_id || row?.id}
                  disabled={busy}
                  onTranscript={(lines) => {
                    setDialogue((prev) => [...prev, ...lines].slice(-40));
                    setSideTab("agent");
                  }}
                  onChanged={() => runPreviewQuiet()}
                />
                <NegotiationMeetingPanel playerId={row?.player_id || row?.id} compact onChanged={() => runPreview()} />
              </>
            ) : null}
          </div>
        </section>
      </div>

      <footer className="nd3-cap">
        <div>
          <span>Cap hit</span>
          <b>{formatMoneyM(offerCapHitNum)}{offerBonusNum > 0 ? <small> incl. bonus</small> : null}</b>
        </div>
        <div>
          <span>{capProj.dealStartsNextYear ? "Space this year" : "Space after"}</span>
          <b className={projectedAfter != null && projectedAfter < 0 ? "is-bad" : ""}>{projectedAfter != null ? formatMoneyM(projectedAfter) : "—"}</b>
        </div>
        <div>
          <span>{capProj.dealStartsNextYear ? "Next year after" : inSeasonCap ? "Next year (info)" : "Next season"}</span>
          <b className={projectedNext != null && projectedNext < 0 ? "is-bad" : ""}>{projectedNext != null ? formatMoneyM(projectedNext) : "—"}</b>
        </div>
        {capProj.capBarPct != null ? (
          <div className="nd3-capbar" title="Cap used after this offer">
            <i
              className={capProj.capBarPct >= 100 ? "is-over" : capProj.capBarPct >= 95 ? "is-tight" : ""}
              style={{ width: `${Math.min(100, capProj.capBarPct)}%` }}
            />
            <em>{Math.round(capProj.capBarPct)}% of the cap</em>
          </div>
        ) : null}
        {capProj.dealStartsNextYear ? <p className="nd3-note">Starts next season, so it doesn't touch this year's cap.</p> : null}
      </footer>
      {signedDeal ? (
        <div className={`nd2-signed${signedDeal.aav != null && signedDeal.aav >= 7 ? " is-marquee" : " is-routine"}`} role="alertdialog" aria-modal="true" aria-labelledby="nd2-signed-title">
          <div className="nd2-signed__card">
            <span className="nd2-signed__kicker">Contract desk</span>
            <h3 id="nd2-signed-title">{signedDeal.name}</h3>
            <p className="nd2-signed__who">Deal signed</p>
            {signedDeal.aav != null && signedDeal.years != null ? (
              <p className="nd2-signed__terms">{formatMoneyM(signedDeal.aav)} × {signedDeal.years} {signedDeal.years === 1 ? "year" : "years"}</p>
            ) : null}
            <p className="nd2-signed__body">{signedDeal.message || `${signedDeal.name} accepted your offer and is staying.`}</p>
            <button type="button" className="nd-btn nd-btn--primary nd2-signed__btn" autoFocus onClick={() => onBack?.()}>
              Continue
            </button>
          </div>
        </div>
      ) : null}
    </div>
  );
}
