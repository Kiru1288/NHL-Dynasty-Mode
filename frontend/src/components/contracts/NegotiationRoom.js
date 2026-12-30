import React, { useEffect, useRef } from "react";
import { createPortal } from "react-dom";

/**
 * Standalone negotiation pop-up used by the Re-sign desk and Free Agency.
 * It takes over the whole screen (portal on <body>) so the offer, the conversation
 * and the player's file each get a full column instead of being squeezed into a side panel.
 */
export default function NegotiationRoom({ open = true, kicker = "Negotiation", title = "Negotiation room", onClose, children }) {
  useEffect(() => {
    if (!open) return undefined;
    const onKey = (e) => {
      if (e.key === "Escape") onClose?.();
    };
    window.addEventListener("keydown", onKey);
    const prev = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    return () => {
      window.removeEventListener("keydown", onKey);
      document.body.style.overflow = prev;
    };
  }, [open, onClose]);

  if (!open || typeof document === "undefined") return null;
  return createPortal(
    <div className="nroom" role="dialog" aria-modal="true" aria-label={title}>
      <header className="nroom-bar">
        <div className="nroom-bar__title">
          <span>{kicker}</span>
          <strong>{title}</strong>
        </div>
        <button type="button" className="nroom-close" onClick={onClose} aria-label="Leave the room">
          Leave the room <b aria-hidden="true">✕</b>
        </button>
      </header>
      <div className="nroom-body">{children}</div>
    </div>,
    document.body
  );
}

/** Chat-style transcript: agent on the left, you on the right, GM notes as pixel captions. */
export function NegotiationTranscript({ lines = [], pending = false, agentName = "Agent" }) {
  const ref = useRef(null);
  useEffect(() => {
    const el = ref.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [lines.length, pending]);
  const initials = String(agentName || "A")
    .split(/\s+/)
    .map((w) => w[0])
    .join("")
    .slice(0, 2)
    .toUpperCase();
  return (
    <div className="nroom-chat" ref={ref} aria-live="polite">
      {lines.map((l, i) => (
        <div key={`${i}-${l.who}`} className={`nroom-line is-${l.who}`}>
          {l.who === "agent" || l.who === "player" ? (
            <span className="nroom-line__face" aria-hidden="true">
              {l.who === "agent" ? initials : "#"}
            </span>
          ) : null}
          <div className="nroom-line__bubble">
            {l.who !== "note" && l.name ? <span className="nroom-line__who">{l.name}</span> : null}
            <p>{l.text}</p>
          </div>
        </div>
      ))}
      {pending ? (
        <div className="nroom-line is-agent is-typing">
          <span className="nroom-line__face" aria-hidden="true">{initials}</span>
          <div className="nroom-line__bubble">
            <p>
              <i />
              <i />
              <i />
            </p>
          </div>
        </div>
      ) : null}
    </div>
  );
}

export const CLAUSES = [
  ["None", "None", "You can trade him anywhere."],
  ["M-NTC", "Limited no-trade", "He can block trades to some clubs."],
  ["NTC", "No-trade", "He can block any trade."],
  ["NMC", "No-move", "He can block trades, waivers and the minors."],
];
export const clauseLabel = (code) => CLAUSES.find(([k]) => k === String(code || "None").toUpperCase())?.[1] || "";
const yearsText = (n) => (Number(n) ? `${n} ${Number(n) === 1 ? "year" : "years"}` : "");
export const termText = (n, clause) => [yearsText(n), clause && clause !== "None" ? clauseLabel(clause).toLowerCase() : ""].filter(Boolean).join(", ");

/** His price at one contract length, from the server's list (null when lengths aren't priced). */
export function priceAtTerm(evaluation, years) {
  const row = (evaluation?.term_prices || []).find((t) => Number(t.years) === Number(years));
  return row ? Number(row.aav_m) : null;
}

/** The offer to show after a change of length: at his price it follows his price, else it keeps the same share of it. */
export function offerAfterTermChange(evaluation, aav, fromYears, toYears) {
  const was = priceAtTerm(evaluation, fromYears);
  const now = priceAtTerm(evaluation, toYears);
  if (!was || !now) return null;
  return Math.abs(aav - was) < 0.02 ? now : (aav / was) * now;
}

const LEAN_TEXT = {
  long: "He wants a long deal. Fewer years cost you more a year.",
  short: "He wants a short deal. More years cost you more a year.",
  flat: "Same price at any length.",
};

/** Contract length, with his price on every button. */
export function TermPicker({ options, years, wantYears, evaluation, disabled, onPick, show = money }) {
  const lean = LEAN_TEXT[evaluation?.term_lean];
  const priced = (evaluation?.term_prices || []).length > 0;
  const refused = (evaluation?.term_prices || []).find((t) => Number(t.years) === Number(years))?.ok === false;
  return (
    <div>
      <div className={`nd-seg${priced ? " nd-seg--priced" : ""}`} role="group" aria-label="Contract years">
        {options.map((y) => {
          const price = priceAtTerm(evaluation, y);
          return (
            <button
              key={y}
              type="button"
              className={`${years === y ? "is-active" : ""}${Number(wantYears) === y ? " is-want" : ""}`}
              aria-pressed={years === y}
              aria-label={`${yearsText(y)}${price ? `, his price ${show(price)}` : ""}${Number(wantYears) === y ? ", the length he wants" : ""}`}
              disabled={disabled}
              onClick={() => onPick(y)}
            >
              <b>{y}</b>
              {price ? <small>{show(price)}</small> : null}
            </button>
          );
        })}
      </div>
      {priced && lean ? <p className="nd3-note">{refused ? "He won't sign for that long at his age." : lean}</p> : null}
    </div>
  );
}

/** What to change so he signs, in plain words. */
export function dealAdvice({ accept, waits = false, interest, cut, offer = {}, want = {}, rival = null, reason = "", show = money }) {
  const gap = Number(offer.aav) - Number(want.aav);
  if (accept && waits) return { tone: "yes", title: "He'd likely say yes", help: "He'll want a day or two to think. Pay more for an instant yes." };
  if (accept) return { tone: "yes", title: "He'd sign this", help: gap > 0.05 ? `You're paying ${show(gap)} more than he asks.` : "Make the offer to lock it in." };
  const fixes = [];
  if (gap < -0.004) fixes.push(`${show(-gap)} more a year`);
  // Priced lengths: the years are already in the money, so only the money is short.
  if (!want.priced && Number(want.years) && Number(offer.years) !== Number(want.years)) fixes.push(yearsText(want.years));
  if (want.clause && want.clause !== "None" && want.clause !== offer.clause && offer.clause !== "NMC") fixes.push(`a ${clauseLabel(want.clause).toLowerCase()} clause`);
  if (rival && Number(rival.aav_m) > Number(offer.aav)) fixes.push(`an offer that beats ${rival.team_abbrev || rival.team_name} (${show(rival.aav_m)})`);
  const list = fixes.length > 1 ? `${fixes.slice(0, -1).join(", ")} and ${fixes[fixes.length - 1]}` : fixes[0];
  const close = Number(interest) >= Number(cut) - 8;
  return {
    tone: close ? "close" : "no",
    // Interested enough but short on terms: "Interest 68, signs at 52" can't read as a near miss on interest.
    title: Number(interest) >= Number(cut) && list ? "He's keen, but wants more" : close ? "Close, but not yet" : "He'd say no",
    help: list ? `He wants ${list}.` : reason || "Money isn't the problem. Win him over first.",
  };
}

/** The top of every contract talk: who he is, what he wants, would he sign, what you offer. */
export function DealStand({ face, name, facts = [], want, verdict, interest = null, cut = 62, tries = null, offer }) {
  const v = Number(interest);
  return (
    <section className={`nd3-stand is-${verdict.tone}`} aria-label="Where the deal stands">
      <div className="nd3-him">
        <div className="nd3-face">{face}</div>
        <div>
          <h3>{name}</h3>
          {facts.filter(Boolean).map((f) => <p key={f}>{f}</p>)}
        </div>
      </div>
      <div className="nd3-num is-want">
        <span>{want.label}</span>
        <strong>{want.value}</strong>
        <em>{want.note}</em>
      </div>
      <div className="nd3-verdict-big" aria-live="polite">
        <h4>{verdict.title}</h4>
        <p>{verdict.help}</p>
        {interest != null && Number.isFinite(v) ? (
          <div className="nd3-line">
            <div className="nd3-line__bar">
              <i style={{ width: `${Math.max(3, Math.min(100, v))}%` }} />
              <s style={{ left: `${Math.min(99, cut)}%` }} />
            </div>
            <small>
              <b>Interest {Math.round(v)}</b>
              <span>Signs at {Math.round(cut)}</span>
              {tries != null ? <span>{tries} {tries === 1 ? "no" : "no's"} left before talks end</span> : null}
            </small>
          </div>
        ) : null}
        {verdict.action || null}
      </div>
      <div className="nd3-num is-offer">
        <span>You offer</span>
        <strong>{offer.value}</strong>
        <em>{offer.note}</em>
      </div>
    </section>
  );
}

function money(v) {
  const n = Number(v);
  return Number.isFinite(n) ? `$${n.toFixed(2)}M` : "—";
}

function pick(list, seed) {
  if (!list.length) return "";
  return list[Math.abs(seed) % list.length];
}

function hash(text) {
  let h = 0;
  for (const ch of String(text || "")) h = (h * 31 + ch.charCodeAt(0)) | 0;
  return h;
}

function firstName(name) {
  const s = String(name || "").trim();
  return s.split(/\s+/)[0] || "He";
}

/** How you put the offer across the table, in words. */
export function offerLine({ aav, years, clause = "", bonus = 0, kind = "" }) {
  const bits = [`${money(aav)} a year for ${years} ${Number(years) === 1 ? "year" : "years"}`];
  if (clause && clause !== "None") bits.push(`with a ${clause}`);
  if (Number(bonus) > 0) bits.push(`and ${money(bonus)} up front`);
  if (kind) bits.push(`(${kind})`);
  return `Here's where we are: ${bits.join(" ")}.`;
}

/** The agent's reply to a submitted offer or a "talk to agent" read. */
export function replyLine(result, { counter = null, fallback = "" } = {}) {
  const pr = result?.player_response || {};
  const ev = result?.evaluation || {};
  const spoken = ev.agent_dialogue || pr.agent_dialogue || pr.feedback || ev.reason || result?.reason || "";
  const status = String(result?.status || pr.status || "").toLowerCase();
  if (status === "accepted") return spoken || "You've got a deal. Send the papers over.";
  if (status === "countered" && counter) {
    const clause = counter.nmc ? " with an NMC" : counter.ntc_mode === "MODIFIED" ? " with a modified NTC" : counter.ntc_mode === "FULL" || counter.ntc ? " with an NTC" : "";
    return `${spoken ? `${spoken} ` : ""}We'd sign at ${money(counter.aav_m)} for ${counter.years} ${counter.years === 1 ? "year" : "years"}${clause}.`;
  }
  if (status === "pending") return spoken || "Let me take it to him. Give us a day.";
  if (status === "rejected") return spoken || "That's not going to get it done.";
  return spoken || fallback;
}

/**
 * Opening conversation for a meeting, built from what the club knows going in.
 * kind: "re_sign" | "ufa" | "offer_sheet"
 */
export function openingLines({
  kind = "re_sign",
  playerName = "",
  agentName = "",
  agentStyle = "",
  difficulty = "medium",
  askAav = null,
  askYears = null,
  clause = "",
  interest = "",
  age = null,
  ovr = null,
  competing = 0,
  circling = 0,
  signLikelihood = null,
  rightsTeam = "",
  acceptCut = null,
}) {
  const seed = hash(playerName);
  const first = firstName(playerName);
  const agent = agentName || "His agent";
  const lines = [];
  const lvl = String(interest || "").toLowerCase();

  if (kind === "offer_sheet") {
    lines.push({ who: "note", text: `${playerName} is a restricted free agent. ${rightsTeam || "His club"} can match anything you tender.` });
    lines.push({
      who: "agent",
      name: agent,
      text: pick(
        [
          `If you're serious, put it in writing. ${rightsTeam || "They"} will have a week to match.`,
          `An offer sheet gets everyone's attention. Make it big enough that matching hurts.`,
          `${first} wants to play. A real number forces ${rightsTeam || "his club"}'s hand.`,
        ],
        seed
      ),
    });
    return lines;
  }

  // Greeting coloured by how keen he is.
  const warm = /high|very|strong|elite/.test(lvl);
  const cold = /low|weak|cold/.test(lvl);
  if (kind === "re_sign") {
    lines.push({
      who: "agent",
      name: agent,
      text: warm
        ? pick([`${first} loves it here. Let's not make this complicated.`, `He wants to stay, and his family's settled. Let's find the number.`, `Good news first: ${first} wants to be part of what you're building.`], seed)
        : cold
          ? pick([`I'll be honest with you: ${first} is curious what's out there on July 1.`, `He's open to staying, but he's not giving you a hometown rate.`, `We've had a lot of calls. Convince him this is still the right room.`], seed)
          : pick([`${first} is open to staying. It comes down to term and money.`, `He likes the group. Show him you value him and we'll get there.`, `We're here to listen. He'd prefer to keep this off the open market.`], seed),
    });
  } else {
    lines.push({
      who: "agent",
      name: agent,
      text: competing > 0
        ? `${first} already has ${competing} ${competing === 1 ? "offer" : "offers"} on the table, so let's be quick about this.`
        : circling > 0
          ? `Our phone's been busy: ${circling} ${circling === 1 ? "club has" : "clubs have"} called about ${first}.`
          : pick([`Thanks for the call. ${first} is weighing where he fits best.`, `${first} wants a real role and a team that can win. Tell me about both.`], seed),
    });
  }

  if (askAav != null) {
    const clauseTxt = clause && clause !== "None" ? `, and the ${clause} isn't optional` : "";
    lines.push({
      who: "agent",
      name: agent,
      text: `We're looking at ${money(askAav)} a year${askYears ? ` over ${askYears} ${Number(askYears) === 1 ? "year" : "years"}` : ""}${clauseTxt}.`,
    });
  }

  if (difficulty === "hard") {
    lines.push({ who: "agent", name: agent, text: pick(["I don't negotiate against myself. Bring a real offer.", "Lowball me and we walk.", "Every dollar under the ask costs you."], seed + 1) });
  } else if (difficulty === "easy") {
    lines.push({ who: "agent", name: agent, text: pick(["We're flexible on the structure if the total is right.", "Get close and we'll meet you in the middle.", "He'd rather sign than drag this out."], seed + 1) });
  }

  const notes = [];
  if (ovr != null) notes.push(`${ovr} OVR`);
  if (age != null) notes.push(`age ${age}`);
  if (agentStyle) notes.push(`agent: ${String(agentStyle).toLowerCase()}`);
  if (signLikelihood != null) notes.push(`${Math.round(Number(signLikelihood) * 100)}% likely to sign somewhere this window`);
  if (acceptCut != null) notes.push(`interest needs to reach ${Math.round(acceptCut)} to sign`);
  if (notes.length) lines.push({ who: "note", text: `GM notebook: ${notes.join(" · ")}.` });
  return lines;
}
