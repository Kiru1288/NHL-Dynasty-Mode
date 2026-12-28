import { useCallback, useEffect, useState } from "react";
import { SCREENS } from "../../game/constants";
import { useGameUI } from "../../game/GameUIContext";

/*
 * Trade demand crisis. The clock is SIM DAYS (backend: remaining_days / initial_days;
 * it only runs while you advance the calendar). It used to show a real-time
 * mm:ss countdown of a legacy seconds field ("20159:09"), which meant nothing.
 *
 * Stages (trade_stability_engine.crisis_stage_from_remaining):
 *   > 2/3 of the clock left  -> 1 Formal demand
 *   > 1/3                    -> 2 Going public
 *   > 0                      -> 3 Severe leverage loss
 *   0                        -> 4 Full breakdown
 */

const STAGES = [
  { n: 1, label: "Formal demand", note: "Private. Trade value has dipped a little." },
  { n: 2, label: "Going public", note: "The story leaks. Other GMs smell blood." },
  { n: 3, label: "Severe leverage loss", note: "Offers collapse. The room is tired of it." },
  { n: 4, label: "Full breakdown", note: "Time is up. The player stops trying and morale drops." },
];

const COMPLAINTS = {
  management: "Lost trust in the front office",
  role: "Unhappy with his role",
  ice_time: "Wants more ice time",
  contract: "Unhappy with his contract",
  coach: "Clashing with the coach",
  losing: "Tired of losing",
  chemistry: "Doesn't fit the room",
  family: "Family reasons",
  location: "Wants a different city",
  relocation: "Doesn't want to move with the club",
  political_usa: "Wants to play in the US",
  political_canada: "Wants to play in Canada",
  locker_room_disruptor: "At odds with the room",
  general: "Wants a fresh start",
};

function humanComplaint(raw) {
  const key = String(raw || "").toLowerCase().trim();
  if (!key) return "—";
  if (COMPLAINTS[key]) return COMPLAINTS[key];
  const s = key.replace(/_/g, " ");
  return s.charAt(0).toUpperCase() + s.slice(1);
}

function DayBar({ remaining, initial }) {
  const total = Math.max(1, Math.round(initial || 1));
  const left = Math.max(0, Math.min(total, Math.ceil(remaining || 0)));
  const cells = Array.from({ length: total }, (_, i) => {
    const dayFromEnd = total - i; // first cells = the days already gone
    const used = i < total - left;
    const ratio = dayFromEnd / total;
    const zone = ratio > 2 / 3 ? 1 : ratio > 1 / 3 ? 2 : 3;
    return { used, zone, key: i };
  });
  const cutA = Math.round(total / 3);
  const cutB = Math.round((total * 2) / 3);
  return (
    <div className="tdc-daybar" style={{ "--tdc-days": total }} aria-hidden="true">
      {cells.map((c) => (
        <i key={c.key} className={`is-z${c.zone}${c.used ? " is-used" : ""}`} />
      ))}
      <b className="tdc-daybar__cut" style={{ left: `${(cutA / total) * 100}%` }} />
      <b className="tdc-daybar__cut" style={{ left: `${(cutB / total) * 100}%` }} />
    </div>
  );
}

// A dismissed demand stays dismissed until it escalates to its next stage. Clearing only the
// local state let the next state refresh / crisis poll put the same popup straight back, and
// "Open Trade Hub" never closed it at all, so it sat on top of the Trade Hub.
const DISMISS_KEY = "tdc-dismissed";
const crisisKey = (c) => (c ? `${c.demand_id || c.player_id || "demand"}:${Number(c.crisis_stage) || 1}` : "");
function readDismissed() {
  try {
    return new Set(JSON.parse(sessionStorage.getItem(DISMISS_KEY) || "[]"));
  } catch {
    return new Set();
  }
}
function rememberDismissed(key) {
  if (!key) return;
  try {
    const set = readDismissed();
    set.add(key);
    sessionStorage.setItem(DISMISS_KEY, JSON.stringify([...set].slice(-40)));
  } catch {
    /* storage off: the in-memory flag below still hides it this session */
  }
}

export function TradeDemandCrisisOverlay() {
  const { franchiseState, setScreen } = useGameUI();
  const raw = franchiseState?.trade_demand_crisis || null;
  const [hidden, setHidden] = useState(() => readDismissed());
  const key = crisisKey(raw);
  const crisis = raw && !hidden.has(key) ? raw : null;

  const dismissCrisis = useCallback(() => {
    rememberDismissed(key);
    setHidden((prev) => new Set(prev).add(key));
  }, [key]);

  const openTradeHub = useCallback(() => {
    dismissCrisis();
    setScreen?.(SCREENS.TRADE);
  }, [dismissCrisis, setScreen]);

  useEffect(() => {
    if (!crisis) return undefined;
    const onKey = (e) => e.key === "Escape" && dismissCrisis();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [crisis, dismissCrisis]);

  if (!crisis) return null;

  const initial = Math.max(1, Number(crisis.initial_days) || 18);
  const remaining = Math.max(0, Number(crisis.remaining_days ?? initial) || 0);
  const daysLeft = Math.ceil(remaining);
  const stage = Math.max(1, Math.min(4, Number(crisis.crisis_stage) || 1));
  const frozen = Boolean(crisis.timer_frozen);
  const dl = crisis.trade_deadline || {};
  const nextStageIn = stage >= 3 ? daysLeft : Math.max(0, Math.ceil(remaining - (stage === 1 ? (initial * 2) / 3 : initial / 3)));
  const urgent = !frozen && (stage >= 3 || daysLeft <= 3);

  const agent = crisis.agent || {};
  const dests = Array.isArray(crisis.preferred_destinations) ? crisis.preferred_destinations : [];
  const allClubs = dests.length >= 30;
  const vb = Number(crisis.value_before);
  const va = Number(crisis.value_after);
  const vDelta = Number.isFinite(vb) && Number.isFinite(va) ? va - vb : null;
  const flags = [
    crisis.public_demand || crisis.leaked ? "Public" : null,
    crisis.disruptor ? "Disrupting the room" : null,
  ].filter(Boolean);

  return (
    <div className="trade-crisis-overlay tdc-wrap" role="dialog" aria-modal="true" aria-labelledby="trade-crisis-title">
      <div className="trade-crisis-overlay__backdrop" />
      <section className={`tdc${urgent ? " is-urgent" : ""}${frozen ? " is-frozen" : ""}`}>
        <header className="tdc__head">
          <div className="tdc__kicker">
            <span className="tdc__chip">Trade demand</span>
            <span className="tdc__tag">Stage {stage} of 4 · {STAGES[stage - 1].label}</span>
            {flags.map((f) => <span key={f} className="tdc__flag">{f}</span>)}
          </div>
          <h2 id="trade-crisis-title" className="tdc__title">{crisis.player_name || "Player"}</h2>
          {crisis.body ? <p className="tdc__body">{crisis.body}</p> : null}
        </header>

        <div className="tdc__clock">
          <div className="tdc__clock-num">
            <strong>{frozen ? "II" : daysLeft}</strong>
            <span>{frozen ? "Clock paused" : daysLeft === 1 ? "sim day left" : "sim days left"}</span>
          </div>
          <div className="tdc__clock-track">
            <DayBar remaining={remaining} initial={initial} />
            <p className="tdc__clock-note">
              {frozen
                ? dl.past_in_season_deadline || dl.past_deadline
                  ? "Past the trade deadline: the clock is paused until the off-season."
                  : "The clock only runs during the regular season."
                : stage >= 3
                  ? `${daysLeft} ${daysLeft === 1 ? "day" : "days"} until a full breakdown. Only counts while you sim.`
                  : `Goes to stage ${stage + 1} in ${nextStageIn} ${nextStageIn === 1 ? "day" : "days"}. Only counts while you sim.`}
              {!frozen && dl.days_to_deadline != null && dl.days_to_deadline >= 0 && !dl.past_deadline
                ? ` Trade deadline in ${dl.days_to_deadline} days.`
                : ""}
            </p>
          </div>
        </div>

        <ol className="tdc__stages">
          {STAGES.map((s) => (
            <li key={s.n} className={s.n < stage ? "is-past" : s.n === stage ? "is-now" : ""}>
              <em>{s.n}</em>
              <div>
                <strong>{s.label}</strong>
                <small>{s.note}</small>
              </div>
            </li>
          ))}
        </ol>

        <div className="tdc__grid">
          <div className="tdc__cell">
            <span>Why</span>
            <strong>{humanComplaint(crisis.primary_complaint)}</strong>
          </div>
          <div className="tdc__cell">
            <span>Agent</span>
            <strong>{agent.name || "—"}</strong>
            {agent.agency ? <small>{agent.agency}</small> : null}
          </div>
          <div className={`tdc__cell${vDelta != null && vDelta < 0 ? " is-bad" : ""}`}>
            <span>Trade value</span>
            <strong>
              {vDelta == null || vb <= 0 ? "—" : vDelta < 0 ? `Down ${Math.max(1, Math.round((-vDelta / vb) * 100))}%` : "Unchanged"}
            </strong>
            <small>{vDelta != null && vDelta < 0 ? "It keeps falling the longer this drags on" : "Holds while the demand stays private"}</small>
          </div>
          <div className="tdc__cell tdc__cell--wide">
            <span>Will accept a trade to</span>
            {allClubs ? (
              <strong>Any of the 32 clubs</strong>
            ) : dests.length ? (
              <div className="tdc__teams">
                {dests.map((d) => <b key={d}>{d}</b>)}
              </div>
            ) : (
              <strong>Open market</strong>
            )}
          </div>
        </div>

        <footer className="tdc__actions">
          <button type="button" className="tdc__btn" onClick={dismissCrisis}>
            Deal with it later
          </button>
          <button type="button" className="tdc__btn is-primary" onClick={openTradeHub}>
            Open Trade Hub
          </button>
        </footer>
      </section>
    </div>
  );
}
