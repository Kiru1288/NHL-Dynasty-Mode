import React, { useEffect, useState } from "react";
import { readUiScalePreference, writeUiScalePreference, UI_SCALE_PRESETS } from "../utils/fluidUiScale";
import { GRAPHICS_QUALITY_PRESETS, readGraphicsQuality, writeGraphicsQuality } from "../utils/graphicsQuality";
import { menuMusicOn, setMenuMusic } from "../utils/menuMusic";
import { momentsOn, setMoments } from "../components/figure/moments";
import { useGameUI } from "../game/GameUIContext";
import { SCREENS } from "../game/constants";
import "../components/menu/MainMenu.css";

const AUTO_REASON_TEXT = {
  "frame-rate": "because the picture was stuttering",
  "cpu-load": "because the computer was busy",
  battery: "because the battery is low",
  headroom: "because the computer has power to spare",
};

function readLiveQuality() {
  try {
    return JSON.parse(window.sessionStorage.getItem("nhl.graphicsQuality.live") || "null");
  } catch {
    return null;
  }
}

function Choice({ title, note, items, value, onPick }) {
  return (
    <section className="stg-row">
      <div><h2>{title}</h2><p>{note}</p></div>
      <div role="group" aria-label={title}>
        {items.map((x) => <button key={String(x.id)} type="button" className={value === x.id ? "is-on" : ""} aria-pressed={value === x.id} onClick={() => onPick(x.id)}>{x.label}</button>)}
      </div>
    </section>
  );
}

export function SettingsScreen() {
  const { franchiseState, setScreen, goMainMenu } = useGameUI();
  const [scale, setScale] = useState(() => readUiScalePreference());
  const [quality, setQuality] = useState(() => readGraphicsQuality());
  const [music, setMusic] = useState(() => menuMusicOn());
  const [scenes, setScenes] = useState(() => momentsOn());
  const [leaving, setLeaving] = useState("");
  const inFranchise = Boolean(franchiseState?.team);
  const live = readLiveQuality();
  const auto = quality === "auto" && live?.mode === "auto"
    ? ` Right now it is on ${live.tier === "low" ? "Low" : "High"}${AUTO_REASON_TEXT[live.reason] ? ` ${AUTO_REASON_TEXT[live.reason]}` : ""}.`
    : "";
  const back = () => setScreen(inFranchise ? SCREENS.HUB : SCREENS.MENU);

  useEffect(() => {
    const esc = (e) => { if (e.key === "Escape") setScreen(inFranchise ? SCREENS.HUB : SCREENS.MENU); };
    window.addEventListener("keydown", esc);
    return () => window.removeEventListener("keydown", esc);
  }, [inFranchise, setScreen]);

  const leave = async () => {
    setLeaving("busy");
    const { ok } = await goMainMenu();
    if (!ok) setLeaving("failed");
  };

  return (
    <div className="mmn stg">
      <header className="stg-top"><button type="button" onClick={back}>Back</button><h1>Settings</h1></header>
      <main>
        <Choice title="Text and button size" note="Match display picks the size that suits your window." items={UI_SCALE_PRESETS} value={scale} onPick={(id) => { setScale(id); writeUiScalePreference(id); }} />
        <Choice title="Graphics" note={`Low turns off shadows and moving decorations and saves battery. Auto switches for you.${auto}`} items={GRAPHICS_QUALITY_PRESETS} value={quality} onPick={(id) => { setQuality(id); writeGraphicsQuality(id); }} />
        <Choice title="Menu music" note="The song on the main menu and the contract sheet." items={[{ id: true, label: "On" }, { id: false, label: "Off" }]} value={music} onPick={(on) => { setMusic(on); setMenuMusic(on); }} />
        <Choice title="Big moments" note="Five seconds in 3D for a first-round pick, a big signing, a star traded in, a new captain and the Cup. Any key skips it." items={[{ id: true, label: "On" }, { id: false, label: "Off" }]} value={scenes} onPick={(on) => { setScenes(on); setMoments(on); }} />
        {inFranchise ? (
          <section className="stg-row">
            <div><h2>League rules and difficulty</h2><p>Goals, penalties, injuries, trades and money are set in Franchise Command.</p></div>
            <div><button type="button" onClick={() => setScreen(SCREENS.FRANCHISE_COMMAND)}>Open Franchise Command</button></div>
          </section>
        ) : null}
        {inFranchise ? (
          <section className="stg-row">
            <div>
              <h2>Leave for the main menu</h2>
              <p role="status">{leaving === "failed" ? "It could not be saved just now, so you are still in the game. Try again in a moment." : "Your franchise is saved first. Continue brings you back here."}</p>
            </div>
            <div><button type="button" className="is-go" disabled={leaving === "busy"} onClick={leave}>{leaving === "busy" ? "Saving…" : "Save and leave"}</button></div>
          </section>
        ) : null}
      </main>
    </div>
  );
}
