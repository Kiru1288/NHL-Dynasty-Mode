import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useGameUI } from "../../game/GameUIContext";
import { SCREENS } from "../../game/constants";
import { api, getFranchiseSessionId, resolveApiBaseUrl, setFranchiseSessionId } from "../../services/api";
import { markInGame } from "../../utils/inGame";
import { TeamLogo } from "../kit";
import MenuScene from "./MenuScene";
import { iceWipe } from "./iceWipe";
import "./MainMenu.css";

/* The first thing you see: carry on, start fresh, load a franchise (backend: services/save_vault.py). */

const CLUBS = [
  ["BOS", "Boston Bruins"], ["BUF", "Buffalo Sabres"], ["DET", "Detroit Red Wings"], ["FLA", "Florida Panthers"], ["MTL", "Montreal Canadiens"], ["OTT", "Ottawa Senators"], ["TBL", "Tampa Bay Lightning"], ["TOR", "Toronto Maple Leafs"],
  ["CAR", "Carolina Hurricanes"], ["CBJ", "Columbus Blue Jackets"], ["NJD", "New Jersey Devils"], ["NYI", "New York Islanders"], ["NYR", "New York Rangers"], ["PHI", "Philadelphia Flyers"], ["PIT", "Pittsburgh Penguins"], ["WSH", "Washington Capitals"],
  ["UTA", "Utah Mammoth"], ["ANA", "Anaheim Ducks"], ["CGY", "Calgary Flames"], ["CHI", "Chicago Blackhawks"], ["COL", "Colorado Avalanche"], ["DAL", "Dallas Stars"], ["EDM", "Edmonton Oilers"], ["LAK", "Los Angeles Kings"],
  ["MIN", "Minnesota Wild"], ["NSH", "Nashville Predators"], ["SEA", "Seattle Kraken"], ["SJS", "San Jose Sharks"], ["STL", "St. Louis Blues"], ["VAN", "Vancouver Canucks"], ["VGK", "Vegas Golden Knights"], ["WPG", "Winnipeg Jets"],
];

/** Saves from before the save cards only knew their club by number. */
export function named(s) {
  if (!/^\d+$/.test(String(s?.team ?? ""))) return s;
  const club = CLUBS[Number(s.team)];
  return club ? { ...s, abbr: s.abbr || club[0], team: club[1] } : { ...s, team: "" };
}

export function ago(stamp, now = Date.now()) {
  const m = Math.max(0, Math.round((now / 1000 - Number(stamp || 0)) / 60));
  if (m < 1) return "just now";
  if (m < 60) return `${m} min ago`;
  if (m < 60 * 24) return `${Math.round(m / 60)} h ago`;
  const d = Math.round(m / 1440);
  return d === 1 ? "yesterday" : d < 30 ? `${d} days ago` : new Date(stamp * 1000).toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" });
}

const day = (iso) => (iso ? new Date(`${iso}T12:00:00`).toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" }) : "");
export const where = (s) => [s.phase_label, day(s.date) || (s.season ? `${s.season}-${String(s.season + 1).slice(2)}` : "")].filter(Boolean).join(", ");

/** One card per franchise, newest first, with all its saves inside. */
export function byFranchise(saves) {
  const groups = new Map();
  saves.forEach((s) => {
    const key = s.franchise || `slot:${s.slot}`;
    if (!groups.has(key)) groups.set(key, { key, saves: [] });
    groups.get(key).saves.push(s);
  });
  return [...groups.values()];
}

function Facts({ s }) {
  const cups = Number(s.cups || 0);
  return (
    <dl className="mmn-facts">
      {s.record ? <div><dd>{s.record}</dd><dt>Record</dt></div> : null}
      {s.seasons != null ? <div><dd>{s.seasons}</dd><dt>{s.seasons === 1 ? "Season done" : "Seasons done"}</dt></div> : null}
      {s.seasons != null ? <div className={cups ? "is-gold" : ""}><dd>{cups}</dd><dt>{cups === 1 ? "Cup" : "Cups"}</dt></div> : null}
    </dl>
  );
}

function NewRules({ s, onUse, busy }) {
  if (!s.new_rules?.length) return null;
  return (
    <div className="mmn-rules">
      <h4>The game has changed since this franchise began</h4>
      <ul>{s.new_rules.flatMap((r) => r.notes).map((n) => <li key={n}>{n}</li>)}</ul>
      <p>It keeps playing the way it was. You can switch it over; nothing you have done is lost.</p>
      <button type="button" disabled={busy} onClick={onUse}>Load with the new rules</button>
    </div>
  );
}

/** Delete, asked twice in the same spot. */
function DeleteButton({ label, ask, busy, onYes }) {
  const [sure, setSure] = useState(false);
  if (!sure) return <button type="button" className="is-del" disabled={busy} onClick={() => setSure(true)}>{label}</button>;
  return (
    <span className="mmn-sure" role="group" aria-label={ask}>
      <b>{ask}</b>
      <button type="button" className="is-bad" disabled={busy} autoFocus onClick={() => { setSure(false); onYes(); }}>Yes, delete</button>
      <button type="button" onClick={() => setSure(false)}>Keep</button>
    </span>
  );
}

function SaveRow({ s, busy, onLoad, onDelete, onRename }) {
  const [more, setMore] = useState(false);
  const extra = s.new_rules?.length || s.earlier?.length || s.kind !== "auto";
  const [name, setName] = useState(null);
  return (
    <li className={`mmn-save${s.kind === "auto" ? " is-auto" : ""}`}>
      {name == null ? (
        <span className="mmn-save__what"><b>{s.kind === "auto" ? "Autosave" : s.name}</b><small>{where(s) || "Older save"}{s.record ? `, ${s.record}` : ""}. Saved {ago(s.stamp)}</small></span>
      ) : (
        <form onSubmit={(e) => { e.preventDefault(); onRename(s, name); setName(null); }}>
          <input aria-label="Save name" value={name} maxLength={60} autoFocus onChange={(e) => setName(e.target.value)} />
          <button type="submit" disabled={!name.trim()}>Save name</button>
        </form>
      )}
      <button type="button" className="is-go" disabled={busy} onClick={() => onLoad(s)}>Load</button>
      {extra ? <button type="button" aria-expanded={more} onClick={() => setMore((v) => !v)}>{more ? "Less" : "More"}</button> : null}
      <DeleteButton label="Delete" ask="Delete this save for good?" busy={busy} onYes={() => onDelete([s])} />
      {more ? (
        <div className="mmn-save__more">
          <NewRules s={s} busy={busy} onUse={() => onLoad(s, { rules: "new" })} />
          {s.earlier?.length ? (
            <div className="mmn-early"><h4>Earlier copies of this save</h4>
              {s.earlier.map((c) => <button key={c.id} type="button" disabled={busy} onClick={() => onLoad(s, { copy: c.id })}>Load the one from {new Date(c.stamp * 1000).toLocaleString(undefined, { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" })}</button>)}
            </div>
          ) : null}
          {s.kind === "auto" || name != null ? null : <div className="mmn-save__acts"><button type="button" onClick={() => setName(s.name)}>Rename</button></div>}
        </div>
      ) : null}
    </li>
  );
}

function LoadRoom({ saves, busy, onBack, ...acts }) {
  const groups = useMemo(() => byFranchise(saves), [saves]);
  return (
    <section className="mmn-room" aria-label="Your saves">
      <header><button type="button" onClick={onBack}>Back</button><h2>Load or delete</h2></header>
      <div className="mmn-room__list">
        {groups.length ? groups.map((g) => {
          const top = g.saves[0];
          return (
            <article key={g.key} className="mmn-fr">
              <header>
                {top.abbr ? <TeamLogo team={top.abbr} /> : null}
                <div><h3>{top.abbr ? top.team : top.name}</h3><p>{top.gm ? `GM ${top.gm}` : "Made before saves had cards"}{top.challenge ? `. Challenge: ${top.challenge}` : ""}</p></div>
                <Facts s={top} />
                {g.saves.length > 1 ? <DeleteButton label={`Delete all ${g.saves.length} saves`} ask="Delete this whole franchise for good?" busy={busy} onYes={() => acts.onDelete(g.saves)} /> : null}
              </header>
              <ul>{g.saves.map((s) => <SaveRow key={s.slot} s={s} busy={busy} {...acts} />)}</ul>
            </article>
          );
        }) : <p className="mmn-none">Nothing saved yet. Start a franchise and the game saves it for you as you play.</p>}
      </div>
    </section>
  );
}

const setupShown = () => Boolean(document.querySelector(".setup-config-layout"));

/** The panel on the right: what the lit row will do. */
function Preview({ at, last, groups }) {
  if (at === "continue" && last) {
    return (
      <>
        <div className="mm2-club">{last.abbr ? <TeamLogo team={last.abbr} /> : null}<div><h2>{last.team || last.name}</h2><p>{where(last)}</p></div></div>
        <Facts s={last} />
        <p>{last.gm ? `GM ${last.gm}. ` : ""}Saved {ago(last.stamp)}.</p>
      </>
    );
  }
  if (at === "load") {
    return (
      <>
        <h2>{groups.length ? "Your saves" : "Nothing saved yet"}</h2>
        {groups.length ? (
          <ul className="mm2-saves">{groups.slice(0, 4).map(({ key, saves: [s] }) => <li key={key}>{s.abbr ? <TeamLogo team={s.abbr} /> : null}<span><b>{s.gm ? s.team : s.name}</b><small>{where(s)}. Saved {ago(s.stamp)}</small></span></li>)}</ul>
        ) : <p>The game saves a franchise for you as you play.</p>}
        {groups.length > 4 ? <p>And {groups.length - 4} more.</p> : null}
      </>
    );
  }
  if (at === "challenges") {
    return (
      <>
        <h2>Beat the task</h2>
        <ul className="mm2-list"><li>Take a club with strict rules and hit the target</li><li>Do season jobs and dares for points</li><li>Win prizes that bend the rules</li><li>Build your own and share it</li></ul>
      </>
    );
  }
  if (at === "settings") return <><h2>Settings</h2><p>Change how the game looks, sounds and saves.</p></>;
  return (
    <>
      <h2>Pick your club</h2>
      <div className="mm2-crests">{CLUBS.map(([a]) => <TeamLogo key={a} team={a} />)}</div>
      <p>Choose a club, put in your name and sign the contract.</p>
    </>
  );
}

export default function MainMenu() {
  const { setScreen, setChallengeRoom } = useGameUI();
  const [saves, setSaves] = useState(null);
  const [live, setLive] = useState("");
  const [room, setRoom] = useState("");
  const [busy, setBusy] = useState("");
  const [err, setErr] = useState("");
  const [lit, setLit] = useState("");
  const [going, setGoing] = useState(false);
  const first = useRef(null);

  const read = useCallback(async () => {
    setErr("");
    try {
      await resolveApiBaseUrl();
      const [{ data }, probe] = await Promise.all([api.get("/api/franchise/saves"), api.get("/api/franchise/session").catch(() => null)]);
      setSaves((data?.saves || []).map(named));
      setLive(probe?.data?.exists ? getFranchiseSessionId() : "");
    } catch {
      setSaves([]);
      setErr("The game server is not answering. Start it, then try again.");
    }
  }, []);
  useEffect(() => { markInGame(false); read(); }, [read]);
  useEffect(() => { if (saves && !room) first.current?.focus({ preventScroll: true }); }, [saves, room]);
  useEffect(() => {
    if (!room) return undefined;
    const esc = (e) => { if (e.key === "Escape") setRoom(""); };
    window.addEventListener("keydown", esc);
    return () => window.removeEventListener("keydown", esc);
  }, [room]);

  const enter = () => { markInGame(true); window.location.reload(); };
  const load = async (s, how = {}) => {
    setBusy(s.team || s.name);
    setErr("");
    try {
      const { data } = await api.post("/api/franchise/load", { slot: s.slot, ...how }, { timeout: 120000 });
      setFranchiseSessionId(data.session_id);
      if (data.earlier_copy) window.sessionStorage.setItem("nhl_load_note", `The newest file was damaged, so the copy from ${data.earlier_copy} was opened.`);
      enter();
    } catch (e) {
      setErr(e?.response?.data?.detail || "That save did not load. Try again.");
      setBusy("");
    }
  };
  const act = async (path, body) => {
    try {
      const { data } = await api.post(path, body);
      setSaves((data.saves || []).map(named));
    } catch (e) {
      setErr(e?.response?.data?.detail || "That did not work. Try again.");
    }
  };

  /** The last save of a franchise takes the franchise with it. */
  const wipe = async (list) => {
    const id = list[0].franchise; const gone = new Set(list.map((s) => s.slot));
    const whole = id && !saves.some((s) => s.franchise === id && !gone.has(s.slot));
    setBusy("delete");
    try {
      let data;
      for (const s of list) ({ data } = await api.post("/api/franchise/saves/delete", { slot: s.slot, ...(whole ? { franchise: id } : null) }));
      setSaves((data?.saves || []).map(named));
      if (whole && getFranchiseSessionId() === id) { setFranchiseSessionId(""); setLive(""); }
    } catch (e) {
      setErr(e?.response?.data?.detail || "That did not work. Try again.");
    }
    setBusy("");
  };

  const last = live ? saves?.find((s) => s.franchise === live) || saves?.[0] : saves?.[0];
  const carryOn = () => (live && (!last || last.franchise === live) ? (setBusy(last?.team || "your franchise"), enter()) : load(last));
  const groups = useMemo(() => byFranchise(saves || []), [saves]);
  const count = groups.length;
  const mine = Boolean(last || live);

  // Have the desk ready before anyone asks for it, so the ice never has to wait.
  useEffect(() => { const id = setTimeout(() => { import("../../screens/SetupScreen").catch(() => {}); }, 900); return () => clearTimeout(id); }, []);
  const toSetup = (title, before) => {
    if (going) return;
    setGoing(true);
    iceWipe({ title, ready: setupShown, go: () => { before?.(); setScreen(SCREENS.SETUP); } });
  };

  const off = Boolean(busy) || going;
  const rows = [
    ["Your franchise", [
      mine && { id: "continue", name: "Continue", note: last ? [last.team || last.name, where(last)].filter(Boolean).join(", ") : "Your franchise", run: carryOn },
      count > 0 && { id: "load", name: "Load or delete", note: `${count} saved ${count === 1 ? "franchise" : "franchises"}`, run: () => setRoom("load") },
    ]],
    ["Start fresh", [
      { id: "new", name: "New franchise", note: "Pick a club and sign your contract", run: () => toSetup("New franchise") },
      { id: "challenges", name: "Challenges", note: "Beat a set task, or build one for others", run: () => toSetup("Challenges", () => setChallengeRoom(true)) },
    ]],
    ["Options", [{ id: "settings", name: "Settings", small: true, run: () => setScreen(SCREENS.SETTINGS) }]],
  ].map(([title, list]) => [title, list.filter(Boolean)]).filter(([, list]) => list.length);
  const start = mine ? "continue" : "new";
  const at = rows.some(([, l]) => l.some((r) => r.id === lit)) ? lit : start;
  const move = (e) => {
    const step = { ArrowDown: 1, ArrowUp: -1 }[e.key];
    if (!step) return;
    e.preventDefault();
    const all = [...e.currentTarget.querySelectorAll("button:not(:disabled)")];
    all[(all.indexOf(document.activeElement) + step + all.length) % all.length]?.focus();
  };

  return (
    <div className={`mmn${going ? " is-going" : ""}`}>
      <MenuScene />
      {room === "load" ? (
        <LoadRoom saves={saves || []} busy={Boolean(busy)} onBack={() => setRoom("")} onLoad={load}
          onDelete={wipe} onRename={(s, name) => act("/api/franchise/saves/rename", { slot: s.slot, name })} />
      ) : (
        <main className="mm2">
          <div className="mm2-rail" aria-hidden="true"><div>{[0, 1].map((k) => <div key={k}>{CLUBS.map(([a]) => <TeamLogo key={a} team={a} />)}</div>)}</div></div>
          <div className="mm2-left">
            <h1><span>NHL</span> Dynasty Mode</h1>
            {saves ? (
              <nav aria-label="Main menu" onKeyDown={move}>
                {rows.map(([title, list], n) => (
                  <section key={title} aria-label={title} style={{ "--n": n }}>
                    <h2>{title}</h2>
                    {list.map((r) => (
                      <button key={r.id} ref={r.id === start ? first : null} type="button" disabled={off}
                        className={`mm2-row${r.small ? " is-small" : ""}${at === r.id ? " is-lit" : ""}`}
                        onFocus={() => setLit(r.id)} onPointerEnter={(e) => { if (e.pointerType === "mouse") e.currentTarget.focus({ preventScroll: true }); }} onClick={r.run}>
                        <span><b>{r.name}</b>{r.note ? <small>{r.note}</small> : null}</span>
                      </button>
                    ))}
                  </section>
                ))}
              </nav>
            ) : <p className="mm2-wait" role="status">Looking for your saves</p>}
          </div>
          {saves ? <aside className="mm2-card"><div key={at}><Preview at={at} last={last} groups={groups} /></div></aside> : null}
          <footer className="mm2-keys"><span><kbd>Up</kbd><kbd>Down</kbd> Move</span><span><kbd>Enter</kbd> Select</span></footer>
        </main>
      )}
      {err ? <p className="mmn-err" role="alert">{err} <button type="button" onClick={read}>Try again</button></p> : null}
      {busy ? <div className="mmn-busy" role="status"><b>{busy === "delete" ? "Deleting" : `Opening ${busy}`}</b><i aria-hidden="true" /></div> : null}
    </div>
  );
}
