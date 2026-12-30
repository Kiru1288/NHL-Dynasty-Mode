import React, { Suspense, useEffect, useRef } from "react";
import { useFluidUiScale } from "./hooks/useFluidUiScale";
import { GameUIProvider, useGameUI } from "./game/GameUIContext";
import { SCREENS } from "./game/constants";
import setupTheme from "./soundtrack/JJ's Energy - Felix Weber (FIFA 2014 World Cup Brazil OST).mp3";
import { warmFaces } from "./utils/madePortrait";
import { MENU_MUSIC_EVENT, menuMusicOn } from "./utils/menuMusic";
import { GameCanvas } from "./components/game/GameCanvas";

/** TEMP: remove with frontend/src/dev/EventMenuReplay.js after menu QA */
const EventMenuReplay = React.lazy(() => import("./dev/EventMenuReplay"));

const MomentLayer = React.lazy(() => import("./components/figure/MomentLayer"));
const MainMenu = React.lazy(() => import("./components/menu/MainMenu"));
const SetupScreen = React.lazy(() =>
  import("./screens/SetupScreen").then((m) => ({ default: m.SetupScreen }))
);
const HubScreen = React.lazy(() =>
  import("./screens/HubScreen").then((m) => ({ default: m.HubScreen }))
);
const RosterScreen = React.lazy(() =>
  import("./screens/RosterScreen").then((m) => ({ default: m.RosterScreen }))
);
const StatsCentralScreen = React.lazy(() =>
  import("./screens/StatsCentralScreen").then((m) => ({ default: m.StatsCentralScreen }))
);
const CalendarScreen = React.lazy(() => import("./screens/CalendarScreen"));
const SeasonHubScreen = React.lazy(() => import("./screens/CalendarScreen").then((m) => ({ default: m.SeasonHubScreen })));
const SettingsScreen = React.lazy(() =>
  import("./screens/SettingsScreen").then((m) => ({ default: m.SettingsScreen }))
);
const OfficeScreen = React.lazy(() =>
  import("./screens/OfficeScreen").then((m) => ({ default: m.OfficeScreen }))
);
const TradeHub = React.lazy(() => import("./screens/TradeHub"));
const DeadlineDayScreen = React.lazy(() => import("./screens/TradeHub").then((m) => ({ default: m.DeadlineDayScreen })));
const DraftClass = React.lazy(() => import("./screens/DraftClass"));
const DraftLottery = React.lazy(() => import("./screens/DraftLottery"));
const TeamNeeds = React.lazy(() => import("./screens/TeamNeeds"));
const StorylinesScreen = React.lazy(() => import("./screens/StorylinesScreen"));
const ChemistryScreen = React.lazy(() => import("./screens/ChemistryScreen"));
const EditLines = React.lazy(() => import("./screens/editLines"));
const AhlCenter = React.lazy(() => import("./screens/AhlCenter"));
const EuropeScreen = React.lazy(() => import("./screens/EuropeScreen"));
const GmOfficeScreen = React.lazy(() => import("./screens/GmOfficeScreen"));
const ProspectSigningScreen = React.lazy(() => import("./screens/ProspectSigningScreen"));
const PuckGptScreen = React.lazy(() => import("./screens/PuckGptScreen"));
const PuckBuddy = React.lazy(() => import("./components/game/PuckBuddy"));
const CapLedger = React.lazy(() => import("./screens/CapLedger"));
const FreeAgency = React.lazy(() => import("./screens/FreeAgency"));
const LeagueOperations = React.lazy(() => import("./screens/LeagueOperations"));
const FranchiseIdentity = React.lazy(() => import("./screens/FranchiseIdentity"));
const LegacyHall = React.lazy(() => import("./screens/LegacyHall"));
const FranchiseCommand = React.lazy(() => import("./screens/FranchiseCommand"));
const SimTracker = React.lazy(() => import("./screens/SimTracker"));
const NegotiationTable = React.lazy(() => import("./screens/NegotiationTable"));
const CaptainChoice = React.lazy(() => import("./components/captain/CaptainChoice"));

function ScreenLoadingFallback({ label = "Loading…" }) {
  return <div className="scr-wait" role="status"><b>{label}</b><i aria-hidden="true" /></div>;
}

/**
 * Keeps one bad render from blanking the whole game (the "white screen" that needed a
 * refresh). A stale lazy chunk after a dev rebuild (ChunkLoadError) reloads the page once;
 * any other crash shows a recovery card with Try again / Back to hub.
 */
class ScreenErrorBoundary extends React.Component {
  constructor(props) {
    super(props);
    this.state = { error: null };
  }

  static getDerivedStateFromError(error) {
    return { error };
  }

  componentDidCatch(error, info) {
    // eslint-disable-next-line no-console
    console.error(`[${this.props.name || "screen"}] crashed:`, error, info?.componentStack);
    const msg = String(error?.name || "") + " " + String(error?.message || "");
    if (/ChunkLoadError|Loading chunk|Loading CSS chunk|dynamically imported module/i.test(msg)) {
      try {
        const key = "nhl_chunk_reload_at";
        const last = Number(window.sessionStorage.getItem(key) || 0);
        if (Date.now() - last > 15000) {
          window.sessionStorage.setItem(key, String(Date.now()));
          window.location.reload();
        }
      } catch (_e) {
        window.location.reload();
      }
    }
  }

  render() {
    const { error } = this.state;
    if (!error) return this.props.children;
    const reset = () => this.setState({ error: null });
    return (
      <div className="screen-crash">
        <div className="screen-crash__card">
          <span className="screen-crash__kicker">Penalty on the play</span>
          <h2>{this.props.name === "hub" ? "The office lights flickered" : "This screen hit a snag"}</h2>
          <p>Your franchise is safe. Try again, or head back to the office.</p>
          <code>{String(error?.message || error).slice(0, 180)}</code>
          <div className="screen-crash__actions">
            <button type="button" onClick={reset}>Try again</button>
            {this.props.onHub ? (
              <button type="button" className="is-go" onClick={() => { reset(); this.props.onHub(); }}>Back to hub</button>
            ) : null}
            <button type="button" onClick={() => window.location.reload()}>Reload game</button>
          </div>
        </div>
      </div>
    );
  }
}

function SetupScreenFallback() {
  return <ScreenLoadingFallback label="Loading franchise setup…" />;
}

const isEventMenuReplay =
  typeof window !== "undefined" &&
  new URLSearchParams(window.location.search).get("replayEvents") === "1";

const SETUP_MUSIC_VOLUME = 0.28;
const HUB_FADE_MS = 4500;

function useSetupSoundtrack(screen) {
  const audioRef = useRef(null);
  const fadeFrameRef = useRef(null);
  const intro = screen === SCREENS.MENU || screen === SCREENS.SETUP; // one song from the menu to the signature

  // the men who draw the players' faces get ready once the first screen is up
  useEffect(() => { const t = setTimeout(warmFaces, 1500); return () => clearTimeout(t); }, []);
  useEffect(() => {
    if (!intro) return undefined;

    const audio = new Audio(setupTheme);
    audio.loop = true;
    audio.volume = SETUP_MUSIC_VOLUME;
    audio.preload = "auto";
    audioRef.current = audio;

    return () => {
      if (fadeFrameRef.current != null) {
        cancelAnimationFrame(fadeFrameRef.current);
      }
      audio.pause();
      audio.src = "";
      audioRef.current = null;
    };
  }, [intro]);

  useEffect(() => {
    const audio = audioRef.current;
    if (!audio) return undefined;

    const cancelFade = () => {
      if (fadeFrameRef.current != null) {
        cancelAnimationFrame(fadeFrameRef.current);
        fadeFrameRef.current = null;
      }
    };

    const fadeOutAndStop = () => {
      cancelFade();
      const startVolume = audio.volume;
      const start = performance.now();

      const tick = (now) => {
        const progress = Math.min(1, (now - start) / HUB_FADE_MS);
        audio.volume = Math.max(0, startVolume * (1 - progress));
        if (progress < 1) {
          fadeFrameRef.current = requestAnimationFrame(tick);
        } else {
          audio.pause();
          audio.currentTime = 0;
          audio.volume = SETUP_MUSIC_VOLUME;
          fadeFrameRef.current = null;
        }
      };

      fadeFrameRef.current = requestAnimationFrame(tick);
    };

    if (screen === SCREENS.MENU || screen === SCREENS.SETUP) {
      const tryPlay = () => {
        if (menuMusicOn()) audio.play().catch(() => {});
        else audio.pause();
      };
      tryPlay();
      window.addEventListener(MENU_MUSIC_EVENT, tryPlay);
      window.addEventListener("pointerdown", tryPlay);
      window.addEventListener("keydown", tryPlay);
      return () => {
        cancelFade();
        window.removeEventListener(MENU_MUSIC_EVENT, tryPlay);
        window.removeEventListener("pointerdown", tryPlay);
        window.removeEventListener("keydown", tryPlay);
      };
    }

    if (screen === SCREENS.HUB) {
      if (!audio.paused) {
        fadeOutAndStop();
      }
      return cancelFade;
    }

    cancelFade();
    audio.pause();
    audio.currentTime = 0;
    audio.volume = SETUP_MUSIC_VOLUME;
    return cancelFade;
  }, [screen]);
}

function GameRoot() {
  const { screen, setScreen, hydrateFranchiseHeavyState, franchiseState, refreshFranchise, sessionBootstrapping } = useGameUI();
  // Until the save is back, a screen would claim "no players" or "no games". Say it is loading instead.
  const restoring = sessionBootstrapping && !franchiseState?.team?.name && !franchiseState?.team?.team_name
    && screen !== SCREENS.MENU && screen !== SCREENS.SETUP && screen !== SCREENS.HUB && screen !== SCREENS.SETTINGS;
  const [hubKept, setHubKept] = React.useState(false);
  useEffect(() => {
    if (screen === SCREENS.HUB) setHubKept(true);
    else if (screen === SCREENS.SETUP || screen === SCREENS.MENU) setHubKept(false); // a new franchise starts a fresh hub
  }, [screen]);
  useSetupSoundtrack(screen);

  useEffect(() => {
    const needsRosterBrowser = [
      SCREENS.ROSTER,
      SCREENS.TRADE,
      SCREENS.TEAM_NEEDS,
      SCREENS.CAP_LEDGER,
      SCREENS.EDIT_LINES,
      SCREENS.POWER_PLAY,
      SCREENS.PENALTY_KILL,
    ].includes(screen);
    const needsDraft = screen === SCREENS.DRAFT_CLASS || screen === SCREENS.SCOUTING;
    if (!needsRosterBrowser && !needsDraft) return;
    hydrateFranchiseHeavyState({
      includeRosterBrowser: needsRosterBrowser,
      includeDraftClassRankings: needsDraft,
      includeDraftClassHud: needsDraft,
    });
  }, [screen, hydrateFranchiseHeavyState, franchiseState?.prospect_revision, franchiseState?.franchise_today_iso, franchiseState?.calendar_cursor, franchiseState?.scouting_as_of_iso]);

  return (
    <GameCanvas>
      <Suspense fallback={null}><MomentLayer /></Suspense>
      {screen === SCREENS.MENU ? <Suspense fallback={<ScreenLoadingFallback label="Loading…" />}><MainMenu /></Suspense> : null}
      {screen === SCREENS.SETUP && (
        <Suspense fallback={<SetupScreenFallback />}>
          <SetupScreen />
        </Suspense>
      )}
      {(screen === SCREENS.HUB || hubKept) && (
        // Own Suspense boundary: a menu that is still loading must not unmount the
        // office. display:none also drops the WebGL context, so a parked hub stays
        // in layout (invisible, no pointer) and wakes when you come back.
        <Suspense fallback={null}>
          <div
            className={`hub-keepalive${screen === SCREENS.HUB ? "" : " is-parked"}`}
            data-keepalive-hidden={screen === SCREENS.HUB ? undefined : "true"}
            inert={screen === SCREENS.HUB ? undefined : true}
          >
            <ScreenErrorBoundary name="hub">
              <HubScreen active={screen === SCREENS.HUB} />
            </ScreenErrorBoundary>
          </div>
        </Suspense>
      )}
      {restoring ? <ScreenLoadingFallback label="Loading your franchise…" /> : screen !== SCREENS.HUB && screen !== SCREENS.MENU ? (
      <Suspense fallback={<ScreenLoadingFallback label="Loading screen…" />}>
        <ScreenErrorBoundary key={screen} name={screen} onHub={() => setScreen(SCREENS.HUB)}>
        {screen === SCREENS.ROSTER && <RosterScreen />}
        {screen === SCREENS.CALENDAR && <CalendarScreen />}
        {screen === SCREENS.SEASON_HUB && <SeasonHubScreen />}
        {screen === SCREENS.SIM_TRACKER && (
          <SimTracker
            onExit={async () => {
              if (!/^playoff/.test(String(franchiseState?.phase || franchiseState?.season_phase || ""))) return setScreen(SCREENS.CALENDAR);
              await refreshFranchise();       // a playoff game goes back to the bracket, with its result in
              return setScreen(SCREENS.HUB);
            }}
          />
        )}
        {screen === SCREENS.STORYLINES && <StorylinesScreen />}
        {screen === SCREENS.CHEMISTRY && <ChemistryScreen />}
        {screen === SCREENS.EDIT_LINES && <EditLines />}
        {screen === SCREENS.AHL_CENTER && <AhlCenter />}
        {screen === SCREENS.EUROPE && <EuropeScreen />}
        {screen === SCREENS.GM_OFFICE && <GmOfficeScreen />}
        {screen === SCREENS.PROSPECT_SIGNING && <ProspectSigningScreen />}
        {screen === SCREENS.POWER_PLAY && <EditLines />}
        {screen === SCREENS.PENALTY_KILL && <EditLines />}
        {screen === SCREENS.STATS && <StatsCentralScreen />}
        {screen === SCREENS.TRADE && <TradeHub />}
        {screen === SCREENS.DEADLINE_DAY && <DeadlineDayScreen />}
        {screen === SCREENS.DRAFT_CLASS && <DraftClass />}
        {screen === SCREENS.DRAFT_LOTTERY && <DraftLottery />}
        {screen === SCREENS.TEAM_NEEDS && <TeamNeeds />}
        {screen === SCREENS.SCOUTING && <DraftClass key="ops" startOn="war" />}
        {screen === SCREENS.PUCKGPT && <PuckGptScreen />}
        {screen === SCREENS.OFFICE && <OfficeScreen />}
        {screen === SCREENS.NEGOTIATIONS && <NegotiationTable />}
        {screen === SCREENS.LEAGUE_OPERATIONS && <LeagueOperations />}
        {screen === SCREENS.GM_WORLD && <LeagueOperations />}
        {screen === SCREENS.FRANCHISE_IDENTITY && <FranchiseIdentity />}
        {screen === SCREENS.LEGACY_HALL && <LegacyHall />}
        {screen === SCREENS.FRANCHISE_COMMAND && <FranchiseCommand />}
        {screen === SCREENS.CAP_LEDGER && <CapLedger />}
        {screen === SCREENS.FREE_AGENCY && <FreeAgency />}
        {screen === SCREENS.SETTINGS && <SettingsScreen />}
        {screen === SCREENS.PLACEHOLDER && <CommandPlaceholderScreen />}
        </ScreenErrorBoundary>
      </Suspense>
      ) : null}
      <Suspense fallback={null}>
        <PuckBuddy />
      </Suspense>
      <DeadlineInvite screen={screen} />
      {franchiseState?.captain_choice?.open && !franchiseState.fantasy_draft_pending && !franchiseState.expansion_draft_pending && screen !== SCREENS.SETUP && screen !== SCREENS.MENU && screen !== SCREENS.SIM_TRACKER ? (
        <Suspense fallback={null}><CaptainChoice season={franchiseState.captain_choice.season} /></Suspense>
      ) : null}
    </GameCanvas>
  );
}

/** The sim stopped on trade deadline day: join the war room or hand it to the staff. */
function DeadlineInvite({ screen }) {
  const { franchiseState, setScreen, mergeFranchiseState, resumeInterruptedSim } = useGameUI();
  const [hiddenAt, setHiddenAt] = React.useState(null);
  const [busy, setBusy] = React.useState(false);
  const pending = Boolean(franchiseState?.flags?.deadline_day_pending);
  // "Not yet" hides it until the next state refresh (a blocked sim brings it back).
  if (!pending || screen === SCREENS.DEADLINE_DAY || screen === SCREENS.SETUP || screen === SCREENS.MENU || (hiddenAt !== null && hiddenAt === franchiseState)) return null;
  const skip = async () => {
    setBusy(true);
    try {
      const { skipDeadlineDay } = await import("./services/franchiseService");
      const r = await skipDeadlineDay();
      if (r?.state) mergeFranchiseState?.(r.state);
      // Staff handoff clears the block — pick up any paused bulk (season / week) sim.
      resumeInterruptedSim?.();
    } catch (e) {
      // Leave the invite up; the sim stays blocked until the day is handled.
    } finally {
      setBusy(false);
    }
  };
  return (
    <div className="ddi" role="dialog" aria-label="Deadline Day">
      <div className="ddi-card">
        <h2>Deadline Day</h2>
        <p>Trades close at 3:00 PM. After that your roster is set for the playoffs.</p>
        <ul className="ddi-bullets">
          <li>Take calls from other GMs, or call them.</li>
          <li>See every trade in the league as it happens.</li>
          <li>You can make six moves of your own: offer a player around, or chase one.</li>
        </ul>
        <div className="ddi-acts">
          <button type="button" className="ddw-btn is-go is-big" onClick={() => setScreen(SCREENS.DEADLINE_DAY)}>Run the day</button>
          <button type="button" className="ddw-btn" disabled={busy} onClick={skip}>{busy ? "Staff on the phones…" : "Let my staff do it"}</button>
          <button type="button" className="ddi-later" onClick={() => setHiddenAt(franchiseState)}>Not yet</button>
        </div>
      </div>
    </div>
  );
}

function CommandPlaceholderScreen() {
  const { commandPlaceholder, setScreen } = useGameUI();
  const payload = commandPlaceholder || {
    title: "Coming Soon",
    subtitle: "This feature does not have a dedicated screen yet.",
    description: "",
    targetId: "",
  };

  return (
    <div
      className="command-placeholder-screen register-office"
      data-register="office"
      style={{
        minHeight: "100%",
        display: "grid",
        placeItems: "center",
        padding: 24,
        background:
          "radial-gradient(circle at 50% 18%, rgba(201,168,106,0.08), transparent 36%), linear-gradient(180deg, #141820 0%, #0c0e14 100%)",
        color: "var(--office-text, #ece8e0)",
        fontFamily: 'var(--font-office-display, "Archivo Black", sans-serif)',
      }}
    >
      <div
        className="command-placeholder-card"
        style={{
          width: "min(520px, 100%)",
          padding: "20px 22px",
          borderRadius: 6,
          border: "1px solid rgba(255,255,255,0.08)",
          background: "rgba(8,10,14,0.94)",
          boxShadow: "0 18px 42px rgba(0,0,0,0.48)",
          position: "relative",
        }}
      >
        <div
          aria-hidden="true"
          style={{
            position: "absolute",
            top: 0,
            left: 0,
            right: 0,
            height: 2,
            background: "linear-gradient(90deg, transparent, #c9a86a, transparent)",
            opacity: 0.55,
          }}
        />
        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: 12,
            marginBottom: 10,
          }}
        >
          <span
            style={{
              color: "#c9a86a",
              fontSize: 11,
              letterSpacing: "0.16em",
              textTransform: "uppercase",
              fontWeight: 800,
            }}
          >
            Office · Filing
          </span>
          <span className="fcn-stamp fcn-stamp--office">Not in service</span>
        </div>
        <h1
          style={{
            margin: "0 0 8px",
            fontSize: "clamp(22px, 3vw, 32px)",
            lineHeight: 1.05,
            letterSpacing: "0.04em",
            textTransform: "uppercase",
          }}
        >
          {payload.title}
        </h1>
        <p
          style={{
            margin: "0 0 10px",
            color: "rgba(220,216,208,0.72)",
            fontSize: 14,
            fontFamily: "Inter, system-ui, sans-serif",
            fontWeight: 600,
          }}
        >
          {payload.subtitle}
        </p>
        {payload.description ? (
          <p
            style={{
              margin: "0 0 14px",
              color: "rgba(220,216,208,0.55)",
              lineHeight: 1.45,
              fontSize: 13,
              fontFamily: "Inter, system-ui, sans-serif",
            }}
          >
            {payload.description}
          </p>
        ) : null}
        {payload.targetId ? (
          <code
            style={{
              display: "inline-block",
              marginBottom: 16,
              padding: "4px 8px",
              borderRadius: 2,
              background: "rgba(255,255,255,0.04)",
              color: "rgba(201,168,106,0.85)",
              fontSize: 11,
              letterSpacing: "0.06em",
            }}
          >
            Target: {payload.targetId}
          </code>
        ) : null}
        <button
          type="button"
          className="ui-btn ui-btn--executive"
          onClick={() => setScreen(SCREENS.HUB)}
          style={{
            marginTop: 4,
            minHeight: 40,
            padding: "0 16px",
            cursor: "pointer",
          }}
        >
          Return to Office
        </button>
      </div>
    </div>
  );
}

function FluidUiApp({ children }) {
  useFluidUiScale();
  return children;
}

export default function App() {
  if (isEventMenuReplay) {
    return (
      <FluidUiApp>
        <Suspense fallback={<ScreenLoadingFallback />}>
          <EventMenuReplay />
        </Suspense>
      </FluidUiApp>
    );
  }

  return (
    <FluidUiApp>
      <GameUIProvider>
        <GameRoot />
      </GameUIProvider>
    </FluidUiApp>
  );
}
