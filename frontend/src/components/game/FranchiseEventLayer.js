import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useGameUI } from "../../game/GameUIContext";
import { SCREENS } from "../../game/constants";
import { setLegacyFocus } from "../legacy/legacyApi";
import FranchiseEventOverlay, {
  getCurrentFranchiseEvent,
} from "../../events/FranchiseEventOverlay";
import {
  FRANCHISE_EVENT_LAYER_CLASSES as CLS,
  FRANCHISE_EVENT_TRANSITION_HALF_MS,
  FRANCHISE_EVENT_TRANSITION_MS,
  transitionDelay,
} from "../../events/shared/franchiseEventTransition";

function playoffsAreComplete(franchiseState) {
  return Boolean(
    franchiseState?.playoffs_done ||
      franchiseState?.flags?.playoffs_done ||
      franchiseState?.flags?.playoffs_simulated
  );
}

function eventIdentity(event, phase, stage) {
  const key = event?.key || "";
  return `${key}|${phase}|${stage}`;
}

/** Summer coaching news that needs the GM. Ordinary alerts wait behind these screens, and by the draft it is too late. */
function CoachingNudge({ popups }) {
  const { setScreen, onDismissShowcasePopups } = useGameUI();
  const rows = (Array.isArray(popups) ? popups : []).filter((p) => p && p.summer && p.event_type === "coaching");
  const film = (Array.isArray(popups) ? popups : []).find((p) => p && p.summer && p.event_type === "season_film");
  const job = (Array.isArray(popups) ? popups : []).find((p) => p && p.summer && p.event_type === "gm_job");
  if (job) {
    const go = () => {
      try { sessionStorage.setItem("gmo-tab", "job"); } catch { /* storage off */ }
      onDismissShowcasePopups?.([job.id]);
      setScreen(SCREENS.GM_OFFICE);
    };
    return (
      <aside className="coach-nudge" role="status">
        <small>Your job</small>
        <p><b>{job.headline}.</b> {job.body}</p>
        <div><button type="button" className="is-go" onClick={go}>{job.actions?.[0]?.label || "Open"}</button></div>
      </aside>
    );
  }
  if (!rows.length && film) {
    const done = () => onDismissShowcasePopups?.([film.id]);
    return (
      <aside className="coach-nudge is-film" role="status">
        <small>Film room</small>
        <p><b>{film.headline}.</b> {film.body}</p>
        <div>
          <button type="button" onClick={done}>Later</button>
          <button type="button" className="is-go" onClick={() => {
            try { sessionStorage.setItem("film-open", "latest"); } catch { /* storage off */ }
            setLegacyFocus({ section: "films" });
            done();
            setScreen(SCREENS.LEGACY_HALL);
          }}>Watch</button>
        </div>
      </aside>
    );
  }
  if (!rows.length) return null;
  const clear = () => onDismissShowcasePopups?.(rows.map((p) => p.id));
  return (
    <aside className="coach-nudge" role="status">
      <small>Behind the bench</small>
      {rows.slice(0, 2).map((p) => <p key={p.id}><b>{p.headline}.</b> {p.body}</p>)}
      <div>
        <button type="button" onClick={clear}>Later</button>
        <button type="button" className="is-go" onClick={() => {
          try { sessionStorage.setItem("gmo-tab", "coaches"); } catch { /* storage off */ }
          clear();
          setScreen(SCREENS.GM_OFFICE);
        }}>Open Coaches</button>
      </div>
    </aside>
  );
}

/**
 * Global cinematic franchise events (playoffs + offseason).
 * Sits above ShowcasePopupLayer so menus appear instead of raw JSON popups.
 *
 * Players can leave the timeline to Hub World (trades, stats, office) without
 * advancing the stage; reopen via Hub phase CTA / openFranchiseEvent.
 */
export function FranchiseEventLayer() {
  const {
    franchiseState,
    onContinueOffseason,
    onReopenOffseasonStage,
    onGenerateNextSeason,
    onEnterPlayoffs,
    onAdvanceSeasonPhase,
    franchiseEventForceOpen,
    setFranchiseEventForceOpen,
    franchisePhaseTransition,
    setScreen,
    screen,
  } = useGameUI();

  // Dismissing hides THAT event only. A sticky flag meant that leaving free agency for the
  // hub also hid training camp when the stage later turned over, so camp never showed.
  const [dismissedIdentity, setDismissedIdentity] = useState(null);
  const [pinnedOpen, setPinnedOpen] = useState(false);
  const [motion, setMotion] = useState("hidden");
  const [renderState, setRenderState] = useState(franchiseState);

  const event = useMemo(
    () => getCurrentFranchiseEvent(franchiseState),
    [franchiseState]
  );

  const eventKey = event?.key;
  const phase = String(
    franchiseState?.season_phase || franchiseState?.phase || ""
  ).toLowerCase();
  const stage = String(franchiseState?.offseason_stage || "").toLowerCase();
  const identity = eventIdentity(event, phase, stage);

  const stickyEventRef = useRef(event);
  if (event) stickyEventRef.current = event;

  const phaseAllowsAuto =
    ["playoff_ready", "post_cup", "offseason", "playoffs"].includes(phase) ||
    (phase === "complete" && playoffsAreComplete(franchiseState));
  const inSeasonCinematic = ["opening_night", "trade_deadline"].includes(eventKey);

  const dismissed = dismissedIdentity != null && dismissedIdentity === identity;
  const shouldShow =
    Boolean(event || stickyEventRef.current) &&
    !dismissed &&
    (pinnedOpen || phaseAllowsAuto || inSeasonCinematic);

  const shownEvent = event || stickyEventRef.current;
  const prevIdentityRef = useRef(null);
  const swapTimerRef = useRef(null);
  const exitTimerRef = useRef(null);

  const clearSwapTimer = useCallback(() => {
    if (swapTimerRef.current) {
      window.clearTimeout(swapTimerRef.current);
      swapTimerRef.current = null;
    }
  }, []);

  const clearExitTimer = useCallback(() => {
    if (exitTimerRef.current) {
      window.clearTimeout(exitTimerRef.current);
      exitTimerRef.current = null;
    }
  }, []);

  useEffect(() => {
    return () => {
      clearSwapTimer();
      clearExitTimer();
    };
  }, [clearSwapTimer, clearExitTimer]);

  // Into the new season (camp done → preseason/regular) there is no event left to show.
  // The pinned, sticky overlay used to stay up on the old training-camp screen, which
  // looked frozen until a page refresh.
  useEffect(() => {
    if (event) return;
    if (!["preseason", "regular", "regular_season"].includes(phase)) return;
    if (!pinnedOpen && !stickyEventRef.current) return;
    setPinnedOpen(false);
    stickyEventRef.current = null;
    prevIdentityRef.current = null;
    setMotion("hidden");
    if (typeof setScreen === "function") setScreen(SCREENS.HUB);
  }, [event, phase, pinnedOpen, setScreen]);

  useEffect(() => {
    if (!franchiseEventForceOpen) return;
    setDismissedIdentity(null);
    setPinnedOpen(true);
    setFranchiseEventForceOpen(false);
  }, [franchiseEventForceOpen, setFranchiseEventForceOpen]);

  useEffect(() => {
    if (!shouldShow || !shownEvent) {
      if (motion !== "hidden" && motion !== "exiting") {
        setMotion("hidden");
        prevIdentityRef.current = null;
      }
      return undefined;
    }

    // "exiting" is the leave-to-hub animation. Treating it like "hidden" reopened
    // the menu on top of the office, so the room looked frozen until a refresh.
    if (motion === "hidden") {
      setRenderState(franchiseState);
      setMotion("entering");
      const delay = transitionDelay(FRANCHISE_EVENT_TRANSITION_MS);
      if (!delay) {
        setMotion("visible");
        prevIdentityRef.current = identity;
        return undefined;
      }
      const t = window.setTimeout(() => {
        setMotion("visible");
        prevIdentityRef.current = identity;
      }, delay);
      return () => window.clearTimeout(t);
    }

    if (
      motion === "visible" &&
      prevIdentityRef.current &&
      prevIdentityRef.current !== identity
    ) {
      clearSwapTimer();
      setMotion("swapping-out");
      const half = transitionDelay(FRANCHISE_EVENT_TRANSITION_HALF_MS);
      swapTimerRef.current = window.setTimeout(() => {
        setRenderState(franchiseState);
        setMotion("swapping-in");
        swapTimerRef.current = window.setTimeout(() => {
          setMotion("visible");
          prevIdentityRef.current = identity;
          swapTimerRef.current = null;
        }, half);
      }, half);
    } else if (motion === "visible" && !prevIdentityRef.current) {
      prevIdentityRef.current = identity;
    }

    return clearSwapTimer;
  }, [
    shouldShow,
    franchiseState,
    identity,
    motion,
    clearSwapTimer,
  ]);

  useEffect(() => {
    if (motion === "swapping-out" || motion === "exiting") return;
    setRenderState(franchiseState);
  }, [franchiseState, motion]);

  const handleLeaveToHub = useCallback(() => {
    clearExitTimer();
    const delay = transitionDelay(FRANCHISE_EVENT_TRANSITION_MS);
    if (!delay) {
      setDismissedIdentity(identity);
      setPinnedOpen(false);
      stickyEventRef.current = null;
      setMotion("hidden");
      prevIdentityRef.current = null;
      if (typeof setScreen === "function") setScreen(SCREENS.HUB);
      return;
    }
    setMotion("exiting");
    exitTimerRef.current = window.setTimeout(() => {
      setDismissedIdentity(identity);
      setPinnedOpen(false);
      stickyEventRef.current = null;
      setMotion("hidden");
      prevIdentityRef.current = null;
      exitTimerRef.current = null;
      if (typeof setScreen === "function") setScreen(SCREENS.HUB);
    }, delay);
  }, [clearExitTimer, setScreen, identity]);

  if (!shouldShow || !shownEvent) return null;
  // Screens opened from inside an event (a pick's "find a trade" in the draft room) sit on
  // top: the event waits underneath and comes back when you leave that screen.
  if (screen === SCREENS.TRADE || screen === SCREENS.GM_OFFICE || screen === SCREENS.LEGACY_HALL || screen === SCREENS.SIM_TRACKER) return null;

  const motionClass =
    motion === "entering"
      ? CLS.entering
      : motion === "visible"
        ? CLS.visible
        : motion === "exiting"
          ? CLS.exiting
          : motion === "swapping-out"
            ? CLS.swappingOut
            : motion === "swapping-in"
              ? CLS.swappingIn
              : "";

  const phaseBlurActive = Boolean(franchisePhaseTransition?.active);
  const phaseBlurLabel = String(franchisePhaseTransition?.label || "").trim();

  return (
    <div
      className={`${CLS.root} register-ops ${motionClass}${phaseBlurActive ? ` ${CLS.phaseBlur}` : ""}`}
      data-register="ops"
      role="presentation"
      aria-busy={phaseBlurActive ? "true" : undefined}
    >
      <div className={`${CLS.overlay} ${motionClass}`}>
        <div className={`${CLS.content} ${motionClass}`}>
          <FranchiseEventOverlay
            franchiseState={renderState || franchiseState}
            onClose={handleLeaveToHub}
            onContinueOffseason={onContinueOffseason}
            onReopenOffseasonStage={onReopenOffseasonStage}
            onGenerateNextSeason={onGenerateNextSeason}
            onEnterPlayoffs={onEnterPlayoffs}
            onAdvancePhase={onAdvanceSeasonPhase}
          />
        </div>
        <CoachingNudge popups={franchiseState?.pending_ui_popups} />
        {phaseBlurActive ? (
          <div className="franchise-event-phase-blur" role="status" aria-live="polite">
            <div className="franchise-event-phase-blur__veil" aria-hidden />
            {phaseBlurLabel ? (
              <p className="franchise-event-phase-blur__label">{phaseBlurLabel}</p>
            ) : null}
          </div>
        ) : null}
      </div>
    </div>
  );
}
