import React, { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { useGameUI } from "../../game/GameUIContext";
import { SCREENS } from "../../game/constants";
import { api } from "../../services/api";
import "./MainMenu.css";

/** The hub's Menu button (and Escape): save under a name, settings, back to the main menu. */
export default function PauseMenu({ active }) {
  const { setScreen, goMainMenu, franchiseState, advancing } = useGameUI();
  const [open, setOpen] = useState(false);
  const [name, setName] = useState("");
  const [say, setSay] = useState("");
  const [busy, setBusy] = useState(false);
  const [note, setNote] = useState(() => window.sessionStorage.getItem("nhl_load_note") || "");
  const first = useRef(null);
  useEffect(() => { if (open) first.current?.focus(); }, [open]);
  useEffect(() => {
    if (!open) return undefined;
    const esc = (e) => { if (e.key === "Escape") { e.stopPropagation(); setOpen(false); } };
    window.addEventListener("keydown", esc, true);
    return () => window.removeEventListener("keydown", esc, true);
  }, [open]);
  if (!active || !franchiseState?.team) return null;

  const save = async (e) => {
    e.preventDefault();
    setBusy(true);
    try {
      const { data } = await api.post("/api/franchise/save", { name }, { timeout: 120000 });
      setSay(`Saved as ${data.save.name}.`);
      setName("");
    } catch (x) {
      setSay(x?.response?.data?.detail || "It did not save. Try again.");
    }
    setBusy(false);
  };
  const leave = async () => {
    setBusy(true);
    setSay("Saving…");
    const { ok } = await goMainMenu();
    if (!ok) { setSay("It could not be saved just now, so you are still in the game. Try again in a moment."); setBusy(false); }
  };

  return (
    <>
      <button type="button" className="pse-open" disabled={advancing} onClick={() => { setSay(""); setOpen(true); }}>Menu</button>
      {note ? (
        <div className="pse-note" role="status">
          <p>{note}</p>
          <button type="button" onClick={() => { window.sessionStorage.removeItem("nhl_load_note"); setNote(""); }}>OK</button>
        </div>
      ) : null}
      {open ? createPortal(
        <div className="mmn pse" role="dialog" aria-modal="true" aria-label="Menu" onClick={(e) => { if (e.target === e.currentTarget && !busy) setOpen(false); }}>
          <div className="pse-box">
            <button ref={first} type="button" className="is-go" disabled={busy} onClick={() => setOpen(false)}>Back to the office</button>
            <form onSubmit={save}>
              <label htmlFor="pse-name">Save this franchise</label>
              <div>
                <input id="pse-name" value={name} maxLength={60} placeholder="Name, or leave it blank" autoComplete="off" onChange={(e) => setName(e.target.value)} />
                <button type="submit" disabled={busy}>Save</button>
              </div>
              <p role="status">{say || "The game also saves itself every few minutes."}</p>
            </form>
            <button type="button" disabled={busy} onClick={() => { setOpen(false); setScreen(SCREENS.SETTINGS); }}>Settings</button>
            <button type="button" disabled={busy} onClick={leave}>Main menu</button>
          </div>
        </div>, document.body) : null}
    </>
  );
}
