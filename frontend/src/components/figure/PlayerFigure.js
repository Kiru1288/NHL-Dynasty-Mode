import React, { useEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { api, getApiBaseUrl } from "../../services/api";
import { faceTraits } from "../../utils/lowPolyFace";
import { whoIs } from "../../utils/madePortrait";
import { getNhlHeadshotUrl } from "../../utils/playerHeadshots";
import { useCrestImage } from "../legacy/UniformStudio3D";
import { readFace } from "./facePhoto";
import { paintFace } from "./paintedFace";
import { madeFace, people } from "./people";
import { Skater3D } from "./skater3d";
import "./PlayerFigure.css";

const SKIN = { fair: "#f2c9a8", light: "#e2ad85", medium: "#c98d62", olive: "#b5865a", tan: "#a46d42", brown: "#7b4a2b", deep: "#55311c" };
const HAIR = { black: "#1d1815", dark_brown: "#36261a", brown: "#573b25", auburn: "#683722", red: "#94492a", blond: "#c39c70", dirty_blond: "#8a7050", grey: "#8f8d8a", white: "#c9c5bf" };
const KIT = { home: "Home", away: "Away", alternate: "Third" };
export const PLAIN = { body: "#2b3a78", sleeve: "#2b3a78", shoulder: "#1c2757", stripe_color: "#ffffff", stripe_accent: "#ffcf1f", stripe: "double", waist_stripe: true, collar: "v-neck", collar_color: "#1c2757", number_font: "block", number_color: "#ffffff", number_outline: "#15112b", nameplate: "arched", name_color: "#ffffff", crest_scale: 1, crest_y: 0 };

/** His face, measured for the 3D head: from his headshot when he has one, else a portrait of the face the game drew for him. */
export function useLook(player) {
  const [look, setLook] = useState(null);
  useEffect(() => {
    if (!player) return undefined;
    let live = true;
    const url = getNhlHeadshotUrl(player);
    const wear = (face) => { if (live) setLook({ skin: face.skin, hair: face.hair, face }); };
    const drawn = () => { const t = faceTraits(player); return paintFace(t, SKIN[t.skin], HAIR[t.hairColor] || "#3b2617"); };
    // no photo: the same made-up man the headshots show
    const own = () => Promise.all([whoIs(player), people()]).then(([who]) => madeFace(who)).catch(drawn);
    (url ? readFace(url, getApiBaseUrl() || "").then((face) => face || own()) : own()).then(wear);
    return () => { live = false; };
  }, [player]);
  return look;
}

/** For a scene that can't wait for the photo. */
export const plainLook = () => { const face = paintFace(faceTraits({ id: "x", skin_tone: "light", hair_color: "brown", hair_style: "crop", facial_hair: "none" }), SKIN.light, HAIR.brown); return { skin: face.skin, hair: face.hair, face }; };

const feet = (cm) => { const inch = Math.round(cm / 2.54); return `${Math.floor(inch / 12)}'${inch % 12}"`; };

/** The player in 3D: turn him, dress him, make him play. Opened from his photo in the dossier. */
export default function PlayerFigure({ player, logo, onClose }) {
  const id = String(player?.id || player?.player_id || "");
  const [info, setInfo] = useState(null);
  const [err, setErr] = useState("");
  const [kit, setKit] = useState("home");
  const [move, setMove] = useState("");
  const [bare, setBare] = useState(true);
  const host = useRef(null);
  const man = useRef(null);
  const drag = useRef(null);
  const crest = useCrestImage(info?.club?.crest || null, info?.club ? logo : null, undefined);

  useEffect(() => {
    let live = true;
    api.get(`/api/franchise/player/${encodeURIComponent(id)}/figure`)
      .then(({ data }) => { if (live) { if (data.found) setInfo(data); else setErr("No model for this player yet."); } })
      .catch(() => live && setErr("The model did not load. Close it and try again."));
    return () => { live = false; };
  }, [id]);
  const look = useLook(player);
  useEffect(() => {
    let m;
    try { m = new Skater3D(host.current, { onMoveEnd: () => setMove("") }); } catch { setErr("This browser cannot draw 3D."); return undefined; }
    man.current = m;
    return () => { man.current = null; m.dispose(); };
  }, []);
  const uniform = useMemo(() => (info ? info.kits[kit] || info.kits.home || PLAIN : null), [info, kit]);
  useEffect(() => { if (info && look && man.current) man.current.dress(info, uniform, look, crest, bare); }, [info, look, uniform, crest, bare]);
  const go = (k) => { setMove(k); man.current?.play(k); };
  const ready = !!(info && look);
  useEffect(() => { if (ready) { const t = setTimeout(() => go(info.best), 500); return () => clearTimeout(t); } return undefined; }, [ready, info]);
  useEffect(() => {
    const key = (e) => {
      if (e.key === "Escape") { e.stopPropagation(); onClose(); }
      const n = Number(e.key);
      if (n && info?.moves[n - 1]) { e.stopPropagation(); go(info.moves[n - 1].key); }
    };
    window.addEventListener("keydown", key, true);
    return () => window.removeEventListener("keydown", key, true);
  }, [info, onClose]);

  const shoot = () => {
    const a = document.createElement("a");
    a.href = man.current.photo(`${info.name}${info.number ? ` #${info.number}` : ""}`);
    a.download = `${info.name.replace(/[^\p{L}\p{N}]+/gu, "-")}.png`;
    a.click();
  };

  return createPortal(
    <div className="f3d" role="dialog" aria-modal="true" aria-label={`${player?.name || "Player"} in 3D`}>
      <div className="f3d-stage" ref={host}
        onPointerDown={(e) => { drag.current = [e.clientX, e.clientY]; e.currentTarget.setPointerCapture(e.pointerId); }}
        onPointerMove={(e) => { if (!drag.current) return; man.current?.turn(e.clientX - drag.current[0], e.clientY - drag.current[1]); drag.current = [e.clientX, e.clientY]; }}
        onPointerUp={() => { drag.current = null; }}
        onWheel={(e) => man.current?.zoom(e.deltaY > 0 ? 1.08 : 0.93)}
      />
      <button type="button" className="f3d-close" onClick={onClose}>Back</button>
      <aside className="f3d-side">
        <h2>{info?.number ? <b>{info.number}</b> : null}{player?.name}</h2>
        {info ? <p>{feet(info.cm)}, {Math.round(info.kg * 2.2046)} lb, {info.goalie ? "catches" : "shoots"} {info.hand === "R" ? "right" : "left"}</p> : null}
        {err ? <p role="alert">{err}</p> : null}
        {info ? (
          <>
            <div className="f3d-moves" role="group" aria-label="Moves">
              {info.moves.map((m) => (
                <button key={m.label} type="button" className={move === m.key ? "is-on" : ""} aria-pressed={move === m.key} onClick={() => go(m.key)}>
                  <span>{m.label}{m.note ? <small>{m.note}</small> : null}</span>{m.rating ? <b>{m.rating}</b> : null}
                </button>
              ))}
            </div>
            {Object.keys(info.kits).length > 1 ? (
              <div className="f3d-kits" role="group" aria-label="Sweater">
                {Object.keys(info.kits).map((k) => <button key={k} type="button" className={kit === k ? "is-on" : ""} aria-pressed={kit === k} onClick={() => setKit(k)}>{KIT[k] || k}</button>)}
              </div>
            ) : null}
            <div className="f3d-kits f3d-last">
              <button type="button" aria-pressed={!bare} onClick={() => setBare((v) => !v)}>{info.goalie ? (bare ? "Put mask on" : "Take mask off") : bare ? "Put helmet on" : "Take helmet off"}</button>
              <button type="button" className="f3d-photo" onClick={shoot}>Save a picture</button>
            </div>
          </>
        ) : null}
      </aside>
    </div>, document.body);
}
