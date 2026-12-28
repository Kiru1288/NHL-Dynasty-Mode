/**
 * Design Studio: the Franchise Identity workshop, adapted from the 3D-Modeler drawing board.
 * The layout matches that app: toolbar on top, a 280px tool sidebar, a big canvas, and a
 * 2D/3D toggle with undo, redo, grid and export.
 *
 * Modes:
 *   Jersey   : flat 2D template (front and back; click a panel to paint it) or the 3D jersey.
 *              Covers six slots: home, away, alternate, Heritage Classic, Winter Classic, Stadium Series.
 *   Logo     : layered crest editor (2D) or an extruded, spinning 3D badge.
 *   Arena    : top-down floor plan (2D) or the full barn in 3D: ice with the centre logo,
 *              boards, seating bowl, jumbotron, banners and roof.
 *   Showcase : the reveal. The chosen jersey hangs over the ice in your arena, or outdoors
 *              under the lights with snow for the outdoor games.
 *   Locker   : every jersey in the set on the rack, with the picked one on a turntable.
 *
 * 3D jerseys are pickable like the 3D-Modeler scene: hover lights a panel, click picks it
 * for the Paint inspector. Body patterns and an 8x8 pixel shoulder patch (drawn on a
 * snapping grid) are creative elements that sell jerseys (see legacy_hall.jersey_sales).
 *
 * Every change goes through the parent's `edit(fn)` draft, so nothing is saved until Unveil.
 */
import React, { Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import { CrestBody, FONT_FAMILY, contrastRatio, crestToSvgString } from "./crest";
import CrestEditor, { IconPicker } from "./CrestEditor";
import { REGION_LABEL, patchPalette } from "./UniformStudio3D";
import { BACKDROPS, EXTRA_KITS, SHAPES, STRIPE_SETS, backdropFor, fixReadability, inksOn, readability, roughnessFrom, shapeBox, shineOf } from "./jerseyKits";
import "./identity.css";

const UniformStudio3D = React.lazy(() => import("./UniformStudio3D"));

export const SLOT_META = {
  home: { label: "Home", tag: "" },
  away: { label: "Away", tag: "" },
  alternate: { label: "Third", tag: "Alt" },
  heritage_classic: { label: "Heritage Classic", tag: "Outdoor" },
  winter_classic: { label: "Winter Classic", tag: "Outdoor" },
  stadium_series: { label: "Stadium Series", tag: "Outdoor" },
};
const SLOTS = Object.keys(SLOT_META);
const OUTDOOR = new Set(["heritage_classic", "winter_classic", "stadium_series"]);
const EXTRA_SWATCHES = ["#F3E9D2", "#FFFFFF", "#0B0B0B", "#8A1C1C", "#0E3B2E", "#C9A227", "#7A8CA3"];
const DEFAULT_ARENA = {
  ice_logo: "crest", boards_trim: "primary", name: "Home Arena", shape: "bowl", roof: "modern", lights: "show",
  seat_color: "#1E3A8A", seat_accent: "#F8FAFC", banner_color: "#F8FAFC", ice_tint: "#EAF6FF", center_line: "#D3242C",
  capacity: 18500, jumbotron: true,
  footprint: "modern", end_w: "standard", end_e: "standard", corner_shape: "curved", signature: "none", redline_motif: "none", circle_detail: "none",
  board: "cube", board_face: "classic", ribbon_lower: "score", ribbon_ends: "sponsor", goal_light: "beacon", projection: "none", goal_cue: "strobe",
  banner_style: "classic", retired_display: "banner", stanchion: "seamless", supporters_spot: "none", flags_spot: "none", feature_stair: "none",
  tunnel_home: "sw", tunnel_away: "se", tunnel_style: "plain", mosaic_end: "e", facade_style: "modern", lettering: "block",
  statue_pose: "cup", statue_base: "granite", statue_spot: "gate", mat_exterior: "glass", mat_concourse: "concrete",
  overhang: 0.35, aisle_count: 16, beam_spacing: 6, ice_logo_scale: 1, ice_sheen: 0.5, board_height: 0.5, cam_height: 0.5, cam_angle: 0.5,
  light_ice: 90, light_lower: 60, light_upper: 55, light_rafters: 35, light_entry: 50, crowd_home: 70, crowd_throwback: 10,
  beam_color: "#384467", kick_color: "#FFD400", glass_tint: "#CFE8FF", bench_seat: "#1A1A1A", zamboni_color: "#FFFFFF", board_frame: "#0B1430",
  goal_light_color: "#FF2A2A", marquee_color: "#FFE23A", towel_color: "#FFFFFF",
  corners: { nw: "seats", ne: "seats", sw: "seats", se: "seats" }, seat_paint: {}, board_ads: [], pregame: [], plaza: [], rail_banners: [],
  gates: ["", "", "", ""], events: {}, eras: [],
};
const clone = (x) => JSON.parse(JSON.stringify(x));

export function arenaOf(ident) {
  const c = ident?.colors || {};
  const raw = ident?.arena || {};
  const p = c.primary || DEFAULT_ARENA.seat_color;
  const s2 = c.secondary || DEFAULT_ARENA.seat_accent;
  const acc = c.accent || s2;
  const out = {
    ...DEFAULT_ARENA,
    seat_color: p, seat_accent: s2, banner_color: s2, banner_text_color: p, stair_color: acc, supporters_color: p, tunnel_color: p,
    rail_color: c[raw.boards_trim || "primary"] || p, gate_color: p, pad_color: p, bench_color: p, board_ring: acc, ribbon_color: p,
    pp_color: acc, stall_color: p, mosaic_color: s2,
    name: `${ident?.city || ident?.nickname || "Home"} Arena`,
    ...raw,
  };
  // Older saves: a shape and a dome/barn roof only.
  if (!raw.footprint) out.footprint = { horseshoe: "urban", barn: "barn" }[raw.shape] || "modern";
  if (!raw.corner_shape && ["octagon", "barn"].includes(raw.shape)) out.corner_shape = "square";
  if (!raw.end_e && raw.shape === "horseshoe") out.end_e = "open";
  if (out.roof === "dome") out.roof = "modern";
  if (out.roof === "barn") out.roof = "timber";
  if (!raw.board && raw.jumbotron === false) out.board = "none";
  out.corners = { ...DEFAULT_ARENA.corners, ...(raw.corners || {}) };
  return out;
}

/** A starting point for a special slot: outdoor sets lean throwback. */
export function seedUniform(slot, ident) {
  const c = ident.colors;
  const home = clone(ident.uniforms.home);
  if (slot === "alternate") return { ...home, body: c.secondary, sleeve: c.secondary, shoulder: c.primary, number_color: c.primary, name_color: c.primary };
  if (slot === "heritage_classic") return { ...home, body: "#F3E9D2", sleeve: "#F3E9D2", shoulder: c.primary, stripe: "heritage", stripe_color: c.primary, stripe_accent: c.secondary, collar: "laced-v", number_font: "serif", number_color: c.primary, number_outline: "#F3E9D2", name_color: c.primary, laces: true, vintage: true };
  if (slot === "winter_classic") return { ...home, body: c.primary, sleeve: c.primary, shoulder: c.primary, stripe: "triple", stripe_color: "#F3E9D2", stripe_accent: c.secondary, collar: "laced-v", number_font: "serif", number_color: "#F3E9D2", number_outline: c.secondary, name_color: "#F3E9D2", laces: true, vintage: true, front_text: (ident.nickname || "").toUpperCase().slice(0, 12) };
  if (slot === "stadium_series") return { ...home, body: c.neutral === "#FFFFFF" ? "#14161C" : c.primary, sleeve: "#14161C", shoulder: "#14161C", stripe: "split", stripe_color: c.accent, stripe_accent: c.secondary, collar: "crew", number_font: "condensed", number_color: c.accent, number_outline: "#14161C", name_color: c.accent, laces: false, vintage: false, front_text: (ident.abbreviation || "").slice(0, 4) };
  return home;
}

const PATTERNS = ["none", "pinstripe", "chevron", "pixel", "diagonal", "gradient", "hoops", "checker", "dots", "camo", "waves", "sash", "split", "stars"];
const PATCHES = ["none", "crest", "pixel", "icon", "anniversary", "cup", "star"];
const STAMPS = {
  Crown: ["00000000", "20011002", "22011022", "22222222", "22422422", "22222222", "33333333", "00000000"],
  Puck: ["00000000", "00111100", "01111110", "11444411", "11111111", "01111110", "00111100", "00000000"],
  Heart: ["00000000", "02200220", "22222222", "22222222", "02222220", "00222200", "00022000", "00000000"],
  Bolt: ["00004400", "00044000", "00440000", "04444440", "00004400", "00044000", "00440000", "04400000"],
};
const CREATIVE_TIPS = [
  ["distinct", "Give home and away their own details"], ["stripes", "Signature hem stripes (heritage or triple)"],
  ["laces", "Laced collar"], ["vintage", "Vintage wash"], ["wordmark", "Chest wordmark"], ["yoke", "Contrast shoulder yoke"],
  ["pattern", "Body pattern"], ["pixel_patch", "Draw a pixel shoulder patch (10+ pixels)"], ["alternate", "Add a third jersey"],
  ["specials", "Design a special-event kit"], ["crest", "Use an original crest"], ["crest_craft", "Build a crest with 4-9 layers"],
  ["custom_stripes", "Build your own stripe groups"], ["artwork", "Place artwork or a drawn panel"], ["construction", "Shape the yoke, piping, elbows or hem"],
  ["finish", "Twill crest, stitched or metallic numbers"], ["hidden_detail", "Hide an inscription in the collar"], ["kit_name", "Name the uniform"],
];
const money = (m) => (Number.isFinite(Number(m)) ? `$${Number(m).toFixed(1)}M` : "—");

/** 8x8 pixel patch on a snapping grid (the 3D-Modeler drawing board, shrunk to a patch). */
function PixelPatch({ u, onChange, disabled }) {
  const [ink, setInk] = useState(2);
  const [down, setDown] = useState(false);
  const raw = String(u.patch_pixels || "");
  const px = (raw.length === 64 ? raw : "0".repeat(64)).split("");
  const pal = patchPalette(u);
  const paint = (i) => {
    if (disabled || px[i] === String(ink)) return;
    const n = [...px];
    n[i] = String(ink);
    onChange(n.join(""));
  };
  const mirror = () => onChange(px.map((c, i) => (i % 8 < 4 ? c : px[i - (i % 8) + (7 - (i % 8))])).join(""));
  useEffect(() => {
    const up = () => setDown(false);
    window.addEventListener("pointerup", up);
    return () => window.removeEventListener("pointerup", up);
  }, []);
  return (
    <div className="ds-pixel">
      <div className="ds-pixel__grid" role="grid" aria-label="Pixel patch">
        {px.map((c, i) => (
          <button
            key={i}
            type="button"
            className="ds-pixel__cell"
            style={{ background: pal[Number(c)] || "transparent" }}
            onPointerDown={(e) => { e.preventDefault(); setDown(true); paint(i); }}
            onPointerEnter={() => down && paint(i)}
            aria-label={`pixel ${i + 1}`}
          />
        ))}
      </div>
      <div className="ds-pixel__inks">
        {pal.map((c, i) => (
          <button key={i} type="button" className={`ds-pixel__ink ${ink === i ? "is-on" : ""} ${c ? "" : "is-clear"}`} style={{ background: c || undefined }} onClick={() => setInk(i)} title={i ? `Ink ${i}` : "Eraser"} />
        ))}
      </div>
      <div className="ds-pixel__tools">
        <button type="button" className="ds-tool" disabled={disabled} onClick={mirror}>Mirror</button>
        <button type="button" className="ds-tool" disabled={disabled} onClick={() => onChange(String(ink).repeat(64))}>Fill</button>
        <button type="button" className="ds-tool" disabled={disabled} onClick={() => onChange("0".repeat(64))}>Clear</button>
        {Object.entries(STAMPS).map(([k, rows]) => (
          <button key={k} type="button" className="ds-tool" disabled={disabled} onClick={() => onChange(rows.join(""))}>{k}</button>
        ))}
      </div>
    </div>
  );
}

// Deterministic camo blocks so the flat template and the PNG export never shimmer.
const CAMO = (() => {
  let seed = 11;
  const r = () => { seed = (seed * 9301 + 49297) % 233280; return seed / 233280; };
  return Array.from({ length: 150 }, () => [Math.floor(r() * 50) * 8, Math.floor(r() * 52) * 8, 8 * (1 + Math.floor(r() * 3)), 8 * (1 + Math.floor(r() * 2)), r() < 0.33]);
})();
const STAR_D = (x, y, s) => Array.from({ length: 10 }, (_, k) => {
  const rr = k % 2 ? s * 0.42 : s;
  const a = (Math.PI * k) / 5 - Math.PI / 2;
  return `${k ? "L" : "M"}${(x + Math.cos(a) * rr).toFixed(1)},${(y + Math.sin(a) * rr).toFixed(1)}`;
}).join(" ") + " Z";

function IconSvg({ ic, x, y, size, fill, stroke }) {
  if (!ic || !Array.isArray(ic.paths)) return null;
  const vb = Array.isArray(ic.vb) && ic.vb.length === 4 ? ic.vb : [0, 0, 24, 24];
  return (
    <svg x={x - size / 2} y={y - size / 2} width={size} height={size} viewBox={vb.join(" ")} overflow="visible">
      {ic.paths.map((d, i) => <path key={i} d={d} fill={fill} stroke={stroke} strokeWidth={Math.max(vb[2], vb[3]) / 40} fillRule="evenodd" paintOrder="stroke fill" />)}
    </svg>
  );
}

/** Pattern overlay, chest band, elbow stripes, fabric and shoulder patches for the flat template. */
function FlatExtras({ u, clipId, side, crest, logo, uid, part = "all", editable = false, selMotif = null, onMotif = () => {}, onPatch = null }) {
  const pat = u.pattern || "none";
  const pc = u.pattern_color || u.stripe_accent;
  const patch = u.shoulder_patch || "none";
  const pal = patchPalette(u);
  const px = String(u.patch_pixels || "");
  const tex = u.texture || "knit";
  const sleeveG = (sideK, child) => {
    const [cx, cy, ang] = sideK < 0 ? [33, 184, 29.5] : [367, 184, -29.5];
    return <g key={sideK} transform={`translate(${cx} ${cy}) rotate(${ang})`} pointerEvents="none">{child}</g>;
  };
  const patchAt = (x, y, rot) => (
    <g transform={`translate(${x} ${y}) rotate(${rot})`} pointerEvents={onPatch ? undefined : "none"} className={onPatch ? "ds-hit" : undefined} onClick={onPatch ? (e) => { e.stopPropagation(); onPatch(); } : undefined}>
      {patch === "pixel" ? px.split("").map((c, i) => (pal[Number(c)] ? <rect key={i} x={-16 + (i % 8) * 4} y={-16 + Math.floor(i / 8) * 4} width="4.2" height="4.2" fill={pal[Number(c)]} /> : null))
        : patch === "icon" ? <IconSvg ic={u.patch_icon} x={0} y={0} size={34} fill={u.number_color} stroke={u.number_outline} />
          : patch === "crest" ? <CrestInline crest={crest} logo={logo} x={0} y={0} size={32} id={`${uid}-p${x}`} />
            : (
              <>
                <circle r="15" fill={u.stripe_color} stroke={u.number_outline} strokeWidth="2.5" />
                <text textAnchor="middle" dy="5" fontSize="13" fontWeight="900" fill={u.number_color}>{patch === "anniversary" ? (u.patch_text || "25") : patch === "cup" ? "🏆" : "★"}</text>
              </>
            )}
    </g>
  );
  return (
    <>
      <defs>
        <pattern id={`${clipId}-chk`} width="16" height="16" patternUnits="userSpaceOnUse"><rect width="8" height="8" fill={pc} /><rect x="8" y="8" width="8" height="8" fill={pc} /></pattern>
        <pattern id={`${clipId}-dot`} width="10" height="10" patternUnits="userSpaceOnUse"><circle cx="5" cy="5" r="2.6" fill={pc} /></pattern>
        <pattern id={`${clipId}-mesh`} width="6" height="6" patternUnits="userSpaceOnUse"><rect width="1.8" height="1.8" fill="rgba(0,0,0,.2)" /></pattern>
        <pattern id={`${clipId}-sub`} width="10" height="10" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="2" height="10" fill="rgba(255,255,255,.12)" /></pattern>
        <linearGradient id={`${clipId}-sat`} x1="0" x2="1"><stop offset="0" stopColor="#fff" stopOpacity="0" /><stop offset=".3" stopColor="#fff" stopOpacity=".22" /><stop offset=".5" stopColor="#fff" stopOpacity="0" /><stop offset=".75" stopColor="#fff" stopOpacity=".16" /><stop offset="1" stopColor="#fff" stopOpacity="0" /></linearGradient>
        <linearGradient id={`${clipId}-grad`} {...({ up: { x1: 0, y1: 1, x2: 0, y2: 0 }, across: { x1: 0, y1: 0, x2: 1, y2: 0 }, diagonal: { x1: 0, y1: 0, x2: 1, y2: 1 } }[u.gradient_dir] || { x1: 0, y1: 0, x2: 0, y2: 1 })}><stop offset="0.35" stopColor={pc} stopOpacity="0" /><stop offset="1" stopColor={pc} stopOpacity="0.75" /></linearGradient>
      </defs>
      {u.yoke_sleeves && part !== "pattern" ? <g pointerEvents="none"><path d={SLEEVE_L} fill={u.shoulder} clipPath={`url(#${clipId}-yk)`} /><path d={SLEEVE_R} fill={u.shoulder} clipPath={`url(#${clipId}-yk)`} /><clipPath id={`${clipId}-yk`}><rect x="0" y="0" width="400" height="118" /></clipPath></g> : null}
      {u.elbow_stripes && part !== "pattern" ? [-1, 1].map((k) => <g key={`el${k}`} clipPath={`url(#${clipId}-s${k})`}>{sleeveG(k, <><rect x="-70" y="-122" width="140" height="10" fill={u.stripe_color} /><rect x="-70" y="-106" width="140" height="5" fill={u.stripe_accent} /></>)}</g>) : null}
      {pat !== "none" && part !== "details" ? (
        <g pointerEvents="none">
          {pat === "pinstripe" && Array.from({ length: 50 }, (_, i) => <rect key={i} x={i * 8} y="0" width="1.6" height="440" fill={pc} opacity="0.55" />)}
          {pat === "chevron" && <path d={Array.from({ length: 9 }, (_, i) => `M${70 + i * 30},226 L${85 + i * 30},244 L${100 + i * 30},226`).join(" ")} fill="none" stroke={pc} strokeWidth="9" />}
          {pat === "pixel" && Array.from({ length: 50 }, (_, i) => [0, 1, 2].map((j) => <rect key={`${i}-${j}`} x={i * 8} y={Math.round((300 - i * 4.4 + j * 8) / 8) * 8} width="7" height="7" fill={pc} opacity="0.85" />))}
          {pat === "diagonal" && <path d="M84,330 L316,140 L316,172 L84,362 Z" fill={pc} opacity="0.9" />}
          {pat === "gradient" && <rect x="0" y="0" width="400" height="440" fill={`url(#${clipId}-grad)`} />}
          {pat === "hoops" && [116, 164, 212, 260].map((y) => <rect key={y} x="0" y={y} width="400" height="20" fill={pc} />)}
          {pat === "checker" && <rect x="0" y="0" width="400" height="440" fill={`url(#${clipId}-chk)`} opacity="0.5" />}
          {pat === "dots" && <rect x="0" y="120" width="400" height="320" fill={`url(#${clipId}-dot)`} opacity="0.6" />}
          {pat === "camo" && CAMO.map(([x, y, w, h, dark], i) => <rect key={i} x={x} y={y} width={w} height={h} fill={pc} opacity={dark ? 0.3 : 0.55} />)}
          {pat === "waves" && [220, 250, 280].map((y) => <path key={y} d={Array.from({ length: 41 }, (_, i) => `${i ? "L" : "M"}${i * 10},${(y + Math.sin(i / 40 * Math.PI * 6) * 8).toFixed(1)}`).join(" ")} fill="none" stroke={pc} strokeWidth="7" />)}
          {pat === "sash" && <path d={side === "front" ? "M96,92 L136,92 L316,330 L276,330 Z" : "M264,92 L304,92 L124,330 L84,330 Z"} fill={pc} />}
          {pat === "split" && <rect x="200" y="0" width="200" height="440" fill={pc} />}
          {pat === "stars" && STAR_SPOTS.map(([x, y], i) => ((u.pattern_skip || []).includes(i) ? null : (
            <path key={i} d={STAR_D(x, y, 10)} fill={pc} opacity="0.8" pointerEvents={editable ? "all" : undefined}
              className={editable ? `ds-motif ${selMotif === i ? "is-on" : ""}` : undefined}
              onClick={editable ? (e) => { e.stopPropagation(); onMotif(i); } : undefined} />
          )))}
        </g>
      ) : null}
      {u.chest_band && part !== "pattern" ? (
        <g clipPath={`url(#${clipId}-t)`} pointerEvents="none">
          <rect x="0" y="146" width="400" height="26" fill={u.chest_band_color || u.stripe_color} />
          <rect x="0" y="142" width="400" height="4" fill={u.stripe_accent} />
          <rect x="0" y="172" width="400" height="4" fill={u.stripe_accent} />
        </g>
      ) : null}
      {part !== "pattern" ? [[tex, `${clipId}-t`], [u.sleeve_texture || tex, `${clipId}-sl`]].map(([t, cl]) => (t && t !== "knit" ? (
        <rect key={cl} x="0" y="0" width="400" height="440" pointerEvents="none" clipPath={`url(#${cl})`}
          fill={t === "mesh" ? `url(#${clipId}-mesh)` : t === "satin" ? `url(#${clipId}-sat)` : `url(#${clipId}-sub)`} />
      ) : null)) : null}
      {patch !== "none" && side === "front" && part !== "pattern" ? <>{patchAt(66, 112, -28)}{patchAt(334, 112, 28)}</> : null}
    </>
  );
}

/** Back numbers in the chosen treatment. */
function FlatNumber({ u, num, font, cls, onPick, clipId }) {
  const st = u.number_style || "solid";
  const outer = u.number_outer_color || u.stripe_accent;
  const metal = u.number_finish === "metallic";
  const common = { x: 200, y: 268, textAnchor: "middle", fontFamily: font, fontWeight: 900, fontSize: 150, strokeLinejoin: "round" };
  const fillRef = st === "split" ? `url(#${clipId}-num)` : metal ? `url(#${clipId}-nmt)` : u.number_color;
  return (
    <g className={cls} onClick={() => onPick("number_color")}>
      <defs>
        {st === "split" ? <linearGradient id={`${clipId}-num`} x1="0" y1="0" x2="0" y2="1"><stop offset=".5" stopColor={u.number_color} /><stop offset=".5" stopColor={u.stripe_accent} /></linearGradient> : null}
        {metal ? <linearGradient id={`${clipId}-nmt`} x1="0" y1="0" x2="1" y2="1"><stop offset="0" stopColor={u.number_color} /><stop offset=".42" stopColor={shade(u.number_color, 60)} /><stop offset=".5" stopColor="#FFFFFF" /><stop offset=".6" stopColor={u.number_color} /><stop offset="1" stopColor={shade(u.number_color, -50)} /></linearGradient> : null}
      </defs>
      {st === "drop" || u.number_shadow_color ? <text {...common} x={207} y={275} fill={u.number_shadow_color || "rgba(0,0,0,.35)"}>{num}</text> : null}
      {st === "double" || u.number_outer_color ? <text {...common} fill="none" stroke={outer} strokeWidth="22">{num}</text> : null}
      <text {...common} fill={st === "hollow" ? "none" : fillRef} stroke={u.number_outline} strokeWidth="10"
        strokeDasharray={st === "felt" ? "6 3" : undefined} paintOrder="stroke fill">{num}</text>
      {u.number_stitch ? <text {...common} fill="none" stroke={u.number_stitch} strokeWidth="1.6" strokeDasharray="5 3">{num}</text> : null}
    </g>
  );
}

const KIT_TEMPLATES = [
  ["classic", "Classic", (u) => ({ ...u, pattern: "none", stripe: "double", waist_stripe: true, chest_band: false, elbow_stripes: false, yoke_sleeves: false, number_style: "solid", texture: "knit", vintage: false })],
  ["barber", "Barber pole", (u, c) => ({ ...u, pattern: "hoops", pattern_color: c.secondary, stripe: "none", waist_stripe: false, collar: "laced-v", laces: true, number_style: "felt", number_font: "serif", vintage: true, chest_band: false })],
  ["band", "Chest band", (u, c) => ({ ...u, pattern: "none", chest_band: true, chest_band_color: c.secondary, stripe: "triple", elbow_stripes: true, number_style: "solid" })],
  ["modern", "Sublimated", (u, c) => ({ ...u, pattern: "gradient", pattern_color: c.secondary, texture: "sublimated", stripe: "split", number_style: "double", collar: "crew", nameplate: "straight", number_font: "condensed", chest_band: false })],
  ["sash", "Sash", (u, c) => ({ ...u, pattern: "sash", pattern_color: c.accent, stripe: "single", chest_band: false })],
  ["reverse", "Reverse retro", (u, c) => ({ ...u, body: c.secondary, sleeve: c.secondary, shoulder: c.primary, yoke_sleeves: true, stripe: "heritage", stripe_color: c.primary, stripe_accent: c.accent, number_style: "drop", number_color: c.neutral, number_outline: c.primary, name_color: c.neutral, pattern: "none" })],
  ["bit", "8-bit", (u, c) => ({ ...u, pattern: "pixel", pattern_color: c.accent, texture: "mesh", number_style: "double", number_font: "block", shoulder_patch: "pixel", patch_pixels: STAMPS.Puck.join("") })],
  ["camo", "Camo night", (u, c) => ({ ...u, pattern: "camo", pattern_color: c.secondary, texture: "mesh", number_style: "solid", stripe: "single" })],
  ["split", "Split", (u, c) => ({ ...u, pattern: "split", pattern_color: c.secondary, stripe: "none", waist_stripe: false })],
  ["stars", "Stars", (u, c) => ({ ...u, pattern: "stars", pattern_color: c.neutral, stripe: "triple" })],
  ["pin", "Pinstripe", (u, c) => ({ ...u, pattern: "pinstripe", pattern_color: c.accent, number_style: "split", texture: "satin" })],
  ["dots", "Halftone", (u, c) => ({ ...u, pattern: "dots", pattern_color: c.secondary, texture: "sublimated", number_style: "drop" })],
  ...EXTRA_KITS,
];

function Chips({ value, options, onPick, labels = {} }) {
  return <div className="ds-chips">{options.map((o) => <button key={o} type="button" className={value === o ? "is-on" : ""} onClick={() => onPick(o)}>{labels[o] || o}</button>)}</div>;
}

const ZONES = [
  ["body", "Body"], ["shoulder", "Yoke"], ["sleeve", "Sleeves"], ["sleeve2", "Left sleeve"], ["cuff_color", "Cuffs"], ["side_panel_color", "Side panels"],
  ["hem_color", "Hem"], ["stripe_color", "Stripe"], ["stripe_accent", "Stripe accent"], ["collar_color", "Collar"],
  ["number_color", "Numbers"], ["number_outline", "Number outline"], ["name_color", "Nameplate"],
  ["back_body", "Back panel"], ["elbow_patch_color", "Elbow patches"],
];
const ZONE_LABEL = Object.fromEntries(ZONES);
const newId = (p) => `${p}${Date.now().toString(36).slice(-5)}${Math.floor(Math.random() * 90 + 10)}`;
const defaultSpot = (side) => (String(side).startsWith("sleeve") ? { x: 0, y: -60 } : { x: 200, y: side === "back" ? 350 : 200 });

/** A fresh artwork item, centred on its surface. */
function newArt(kind, side, colors, extra = {}) {
  const onSleeve = String(side).startsWith("sleeve");
  const base = { id: newId("a"), kind, side, ...defaultSpot(side), scale: 1, rotation: 0, flip: false, fill: colors.neutral, stroke: colors.secondary, stroke_width: 2 };
  if (kind === "text") Object.assign(base, { text: "TEXT", font: "block", size: onSleeve ? 18 : 34, spacing: 2, curve: 0 });
  if (kind === "star") Object.assign(base, { fill: colors.accent, stroke: "none", stroke_width: 0, scale: onSleeve ? 0.6 : 1 });
  if (kind === "pixel") Object.assign(base, { pixels: STAMPS.Puck.join(""), fill: colors.neutral, stroke: colors.secondary, color3: colors.accent, color4: colors.primary, scale: onSleeve ? 0.8 : 1 });
  if (kind === "crest") Object.assign(base, { scale: onSleeve ? 0.8 : 1 });
  if (kind === "icon") Object.assign(base, { icon: { icon: "builtin:star", vb: [-24, -24, 48, 48], paths: [STAR_D(0, 0, 20)] } });
  return { ...base, ...extra };
}

function libraryPayload(it) {
  if (it.kind === "pixel") return { pixels: it.pixels };
  if (it.kind === "icon") return { icon: it.icon };
  if (it.kind === "text") return { text: it.text, font: it.font || "block" };
  return {};
}

/** The preset stripes as editable groups (same look, now every band can change). */
function presetToGroups(u) {
  const bands = BANDS[u.stripe] || [];
  if (!bands.length) return [];
  const mk = (zone, y0, h, toPos) => {
    let rows = bands.map(([off, size], i) => ({ y: y0 + off * h, h: size * h, color: u.stripe === "heritage" && i !== 1 ? u.stripe_accent : u.stripe_color }));
    if (u.stripe === "split") {
      const r = rows[0];
      rows = [{ y: r.y, h: r.h * 0.42, color: u.stripe_color }, { y: r.y + r.h * 0.42, h: r.h * 0.16, color: u.stripe_accent }, { y: r.y + r.h * 0.58, h: r.h * 0.42, color: u.stripe_color }];
    }
    const out = rows.map((r, i) => ({ color: r.color, width: Math.max(1, Math.round(r.h)), gap: i < rows.length - 1 ? Math.max(0, Math.round(rows[i + 1].y - (r.y + r.h))) : 0 }));
    const center = (rows[0].y + rows[rows.length - 1].y + rows[rows.length - 1].h) / 2;
    return { id: newId("g"), zone, pos: Math.round(Math.max(0, Math.min(1, toPos(center))) * 1000) / 1000, angle: 0, bands: out };
  };
  const groups = [];
  if (u.waist_stripe !== false) groups.push(mk("body", 322, 420, (y) => (y - 28) / 382));
  groups.push(mk("sleeves", -64, 260, (y) => (y + 150) / 160));
  return groups;
}

function Px({ k }) {
  return <i className={`ds-px ds-px--${k}`} aria-hidden="true" />;
}

// ------------------------------------------------------------------ 2D jersey template
const FRONT_PATH = "M98,62 L124,40 L162,28 Q200,52 238,28 L276,40 L302,62 L316,152 L316,410 L84,410 L84,152 Z";
const SLEEVE_L = "M98,62 L62,74 L10,170 L56,198 L84,152 Z";
const SLEEVE_R = "M302,62 L338,74 L390,170 L344,198 L316,152 Z";
const ALL_PATH = `${FRONT_PATH} ${SLEEVE_L} ${SLEEVE_R}`;
const BANDS = {
  single: [[0, 0.07]], double: [[0, 0.045], [0.07, 0.045]], triple: [[0, 0.035], [0.055, 0.035], [0.11, 0.035]],
  heritage: [[0, 0.03], [0.045, 0.07], [0.13, 0.03]], split: [[0, 0.09]], none: [],
};

function Bands({ u, x0, y0, w, h }) {
  const bands = BANDS[u.stripe] || [];
  return bands.map(([off, size], i) => (
    <g key={i}>
      <rect x={x0} y={y0 + off * h} width={w} height={size * h} fill={u.stripe === "heritage" && i !== 1 ? u.stripe_accent : u.stripe_color} />
      {u.stripe === "split" ? <rect x={x0} y={y0 + off * h + size * h * 0.42} width={w} height={size * h * 0.16} fill={u.stripe_accent} /> : null}
    </g>
  ));
}

function SleeveBands({ u, side, onPick, clipId, cls }) {
  // Cuff runs from the outer tip to the inner corner; bands stack up the sleeve.
  const [cx, cy, ang] = side < 0 ? [33, 184, 29.5] : [367, 184, -29.5];
  return (
    <g clipPath={`url(#${clipId}-s${side})`} onClick={() => onPick("stripe_color")} className={cls}>
      <g transform={`translate(${cx} ${cy}) rotate(${ang})`}><Bands u={u} x0={-70} y0={-64} w={140} h={260} /></g>
    </g>
  );
}

function CrestInline({ crest, x, y, size, logo, id }) {
  if (!crest && logo) return <image href={logo} x={x - size / 2} y={y - size / 2} width={size} height={size} preserveAspectRatio="xMidYMid meet" />;
  if (!crest) return null;
  return (
    <svg x={x - size / 2} y={y - size / 2} width={size} height={size} viewBox="-100 -100 200 200" overflow="visible">
      <CrestBody crest={crest} />
    </svg>
  );
}

// ------------------------------------------------------------------ jersey construction
// Zones, custom stripe groups, drawn panels and movable artwork. Sleeve art and sleeve stripes
// live in each sleeve's own frame (x across the arm, y from the shoulder at -150 to the cuff
// at +10). Everything that moves on the canvas goes through one drag system with handles.
export const SLEEVE_FRAME = { "-1": [33, 184, 29.5], 1: [367, 184, -29.5] };
// The player's right arm is screen-left in the front view and screen-right from the back.
export const armSide = (arm, view) => (arm === "r" ? (view === "back" ? 1 : -1) : (view === "back" ? -1 : 1));
export const STRIPE_ZONES = [["body", "Wrap body"], ["front", "Front only"], ["back", "Back only"], ["body_sleeves", "Body + sleeves"], ["sleeves", "Both sleeves"], ["sleeve_r", "Right sleeve"], ["sleeve_l", "Left sleeve"]];
export const ART_SIDES = [["front", "Front"], ["back", "Back"], ["sleeve_r", "Right sleeve"], ["sleeve_l", "Left sleeve"]];
export const armColor = (u, arm) => (u.sleeve_link === false && arm === "l" ? (u.sleeve2 || u.sleeve) : u.sleeve);
export const STAR_SPOTS = [[120, 170], [180, 220], [250, 160], [290, 240], [140, 270], [220, 300], [270, 300], [110, 230]];
const TORSO_TOP = 28;
const TORSO_H = 382;
const TORSO_SNAPS = [[138, 124, "Upper chest"], [262, 124, "Captain spot"], [200, 196, "Chest centre"], [200, 58, "Back collar"], [200, 372, "Above the hem"], [200, 300, "Lower back"]];
const SLEEVE_SNAPS = [[0, -8, "Cuff"], [0, -110, "Upper arm"], [0, -60, "Mid sleeve"]];

function snapPoint(x, y, frame) {
  const pts = frame == null ? TORSO_SNAPS : SLEEVE_SNAPS;
  let best = null;
  pts.forEach(([sx, sy, label]) => {
    const d = Math.hypot(x - sx, y - sy);
    if (d < 9 && (!best || d < best.d)) best = { x: sx, y: sy, d, label };
  });
  if (best) return { x: best.x, y: best.y, dot: [best.x, best.y], label: best.label };
  const cx = frame == null ? 200 : 0;
  if (Math.abs(x - cx) <= 5) return { x: cx, y, line: true };
  return { x, y };
}

function hemD(u, side) {
  const h = u.hem_shape || "straight";
  if (h === "curved") return "L316,400 Q200,428 84,400";
  if (h === "droptail") return side === "back" ? "L316,402 Q200,442 84,402" : "L316,404 Q200,414 84,404";
  return "L316,410 L84,410";
}
export const torsoD = (u, side) => `M98,62 L124,40 L162,28 Q200,52 238,28 L276,40 L302,62 L316,152 ${hemD(u, side)} L84,152 Z`;
export function yokeD(u, edgeOnly = false) {
  const d = Number(u.yoke_depth || 92);
  const shape = u.yoke_shape || "square";
  if (shape === "raglan") {
    return edgeOnly ? `M156,0 L84,${d + 40} M244,0 L316,${d + 40}` : `M0,0 H156 L84,${d + 40} L0,${d + 40} Z M400,0 H244 L316,${d + 40} L400,${d + 40} Z`;
  }
  const edge = shape === "rounded" ? `M0,${d - 14} Q200,${d + 34} 400,${d - 14}` : shape === "pointed" ? `M0,${d - 22} L200,${d + 26} L400,${d - 22}` : shape === "full" ? `M0,${d + 30} L400,${d + 30}` : `M0,${d} L400,${d}`;
  if (edgeOnly) return edge;
  return shape === "rounded" ? `M0,0 H400 V${d - 14} Q200,${d + 34} 0,${d - 14} Z` : shape === "pointed" ? `M0,0 H400 V${d - 22} L200,${d + 26} L0,${d - 22} Z`
    : shape === "full" ? `M0,0 H400 V${d + 30} H0 Z` : `M0,0 H400 V${d} H0 Z`;
}

/** Bands of a stripe group stacked around its centre line: [{y, h, color}]. */
export function stackBands(group, y0) {
  const bands = Array.isArray(group?.bands) ? group.bands : [];
  const total = bands.reduce((t, b, i) => t + Number(b.width || 0) + (i < bands.length - 1 ? Number(b.gap || 0) : 0), 0);
  let y = y0 - total / 2;
  return bands.map((b) => {
    const r = { y, h: Number(b.width || 0), color: b.color };
    y += Number(b.width || 0) + Number(b.gap || 0);
    return r;
  });
}
const stackTotal = (g) => (g?.bands || []).reduce((t, b, i, arr) => t + Number(b.width || 0) + (i < arr.length - 1 ? Number(b.gap || 0) : 0), 0);

function sleeveArm(view, s) {
  return armSide("r", view) === s ? "r" : "l";
}
const panelD = (pts) => (Array.isArray(pts) && pts.length > 2 ? `${pts.map((p, i) => `${i ? "L" : "M"}${p[0]},${p[1]}`).join(" ")} Z` : "");

/** One artwork item, centred on its own origin. `base` is the fabric colour under it (cut-outs). */
export function ArtShape({ a, crest, logo, uid, base = "#000000", library = [] }) {
  const cut = a.mode === "cutout";
  let fill = cut ? base : !a.fill || a.fill === "none" ? "none" : a.fill;
  const stroke = cut ? "none" : !a.stroke || a.stroke === "none" ? "none" : a.stroke;
  const sw = Number(a.stroke_width ?? 2);
  const gid = `mt-${uid}-${a.id}`;
  const metal = a.finish === "metallic" && fill !== "none" && !cut;
  const defs = metal ? (
    <defs><linearGradient id={gid} x1="0" y1="0" x2="1" y2="1"><stop offset="0" stopColor={fill} /><stop offset=".42" stopColor={shade(fill, 60)} /><stop offset=".5" stopColor="#FFFFFF" /><stop offset=".6" stopColor={fill} /><stop offset="1" stopColor={shade(fill, -50)} /></linearGradient></defs>
  ) : null;
  if (metal) fill = `url(#${gid})`;
  let backing = null;
  if (a.mode === "backing") {
    const [bw, bh] = artBox(a);
    const pad = Number(a.backing_pad ?? 6);
    const c = a.backing_color || "#FFFFFF";
    backing = a.backing_shape === "rect"
      ? <rect x={-bw / 2 - pad} y={-bh / 2 - pad} width={bw + pad * 2} height={bh + pad * 2} rx="6" fill={c} />
      : <ellipse rx={bw / 2 + pad} ry={bh / 2 + pad} fill={c} />;
  }
  let body = null;
  if (a.kind === "text") {
    const text = String(a.text || "").toUpperCase();
    const c = Number(a.curve || 0);
    const common = { fontFamily: FONT_FAMILY[a.font] || FONT_FAMILY.block, fontWeight: 900, fontSize: Number(a.size || 34), letterSpacing: Number(a.spacing || 0),
      fill, stroke, strokeWidth: sw, paintOrder: "stroke fill", strokeLinejoin: "round", textAnchor: "middle" };
    if (Math.abs(c) < 0.02) body = <text {...common} dominantBaseline="central">{text}</text>;
    else {
      const R = 40 + (1 - Math.min(1, Math.abs(c))) * 360;
      const id = `art-${uid}-${a.id}`;
      const d = c > 0 ? `M${-R},${R} A${R},${R} 0 0,1 ${R},${R}` : `M${-R},${-R} A${R},${R} 0 0,0 ${R},${-R}`;
      body = <><defs><path id={id} d={d} /></defs><text {...common} dominantBaseline="central"><textPath href={`#${id}`} startOffset="50%">{text}</textPath></text></>;
    }
  } else if (a.kind === "star") body = <path d={STAR_D(0, 0, 20)} fill={fill} stroke={stroke} strokeWidth={sw} strokeLinejoin="round" />;
  else if (a.kind === "icon") body = <IconSvg ic={a.icon} x={0} y={0} size={40} fill={fill} stroke={stroke} />;
  else if (a.kind === "pixel") {
    const pal = [null, a.stroke && a.stroke !== "none" ? a.stroke : "#071233", a.fill || "#FFFFFF", a.color3 || "#FFE23A", a.color4 || "#D3242C"];
    body = <g>{String(a.pixels || "").split("").map((ch, i) => (pal[Number(ch)] ? <rect key={i} x={-20 + (i % 8) * 5} y={-20 + Math.floor(i / 8) * 5} width="5.2" height="5.2" fill={cut ? base : pal[Number(ch)]} /> : null))}</g>;
  } else if (a.kind === "crest") body = <CrestInline crest={crest} logo={logo} x={0} y={0} size={40} id={`${uid}-a${a.id}`} />;
  else if (a.kind === "panel") body = <path d={panelD(a.points)} fill={fill} stroke={stroke} strokeWidth={sw} strokeLinejoin="round" />;
  else if (a.kind === "mark") {
    const it = library[Number(a.mark)] || null;
    body = it ? <ArtShape a={{ ...it, ...libraryPayload(it), kind: it.kind, id: `${a.id}m`, fill: a.fill, stroke: a.stroke, stroke_width: a.stroke_width }} crest={crest} logo={logo} uid={uid} base={base} /> : null;
  }
  return <>{defs}{backing}{body}</>;
}

function artBox(a) {
  if (a.kind === "text") {
    const n = String(a.text || "").length || 1;
    const size = Number(a.size || 34);
    return [Math.max(20, n * size * 0.66 + n * Number(a.spacing || 0)), size * 1.1 + Math.abs(Number(a.curve || 0)) * size * 1.4];
  }
  if (a.kind === "panel" && Array.isArray(a.points) && a.points.length) {
    const xs = a.points.map((p) => Math.abs(p[0]));
    const ys = a.points.map((p) => Math.abs(p[1]));
    return [Math.max(10, Math.max(...xs) * 2), Math.max(10, Math.max(...ys) * 2)];
  }
  return [44, 44];
}

const rot = (x, y, deg) => {
  const t = (deg * Math.PI) / 180;
  return [x * Math.cos(t) - y * Math.sin(t), x * Math.sin(t) + y * Math.cos(t)];
};
const clampN = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

export function JerseyFlat({
  u, side = "front", crest, logo, preview, onPick = () => {}, active, uid = "j",
  editable = false, sel = null, onSelect = () => {}, onPatch = () => {}, library = [],
  worn = false, showHidden = false, tool = "select", drawPts = null, onDrawClick = null,
}) {
  const svgRef = useRef(null);
  const [drag, setDrag] = useState(null);
  const font = FONT_FAMILY[u.number_font] || FONT_FAMILY.block;
  const clipId = `dsj-${uid}-${side}`;

  const toSvg = (e) => {
    const r = svgRef.current?.getBoundingClientRect();
    if (!r || !r.width) return [0, 0];
    const k = 400 / r.width;
    return [(e.clientX - r.left) * k, (e.clientY - r.top) * (440 / r.height)];
  };
  const begin = (e, spec) => {
    if (!editable) return;
    e.stopPropagation();
    e.preventDefault();
    if (spec.select) onSelect(spec.select);
    if (spec.locked) return;
    try { svgRef.current.setPointerCapture(e.pointerId); } catch { /* old browsers */ }
    const [x, y] = toSvg(e);
    setDrag({ ...spec, sx: x, sy: y, dx: 0, dy: 0, moved: false });
  };
  const move = (e) => {
    if (!drag) return;
    const [x, y] = toSvg(e);
    let dx = x - drag.sx;
    let dy = y - drag.sy;
    if (drag.frame != null) [dx, dy] = rot(dx, dy, -SLEEVE_FRAME[drag.frame][2]);
    setDrag({ ...drag, dx, dy, moved: drag.moved || Math.abs(x - drag.sx) + Math.abs(y - drag.sy) > 1.5 });
  };
  const end = () => {
    if (drag && drag.moved) onPatch(drag.make(drag.dx, drag.dy).mut);
    setDrag(null);
  };
  const live = drag && drag.moved ? drag.make(drag.dx, drag.dy) : null;
  const uu = useMemo(() => {
    if (!live) return u;
    const c = JSON.parse(JSON.stringify(u));
    live.mut(c);
    return c;
  }, [u, drag]); // eslint-disable-line react-hooks/exhaustive-deps

  const name = String(preview?.name || "").toUpperCase();
  const num = String(preview?.number ?? "");
  const hl = (k) => (active === k ? "ds-hit is-active" : "ds-hit");
  const groups = (Array.isArray(uu.stripe_groups) ? uu.stripe_groups : []).filter((g) => !g.hidden);
  const art = (Array.isArray(uu.art) ? uu.art : []).filter((a) => !a.hidden);
  const custom = (uu.stripe_groups || []).length > 0;
  const pick = (k) => { onPick(k); onSelect({ t: "zone", k }); };
  const isSel = (t, id) => sel && sel.t === t && (id == null || sel.id === id);
  const bodyFill = side === "back" && uu.back_body ? uu.back_body : uu.body;
  const fp = torsoD(uu, side);
  const ap = `${fp} ${SLEEVE_L} ${SLEEVE_R}`;
  const baseFor = (s) => (String(s).startsWith("sleeve") ? armColor(uu, s.slice(-1)) : s === "back" && uu.back_body ? uu.back_body : uu.body);
  const glow = 0.03 + (shineOf(uu) / 100) ** 2 * 0.36;
  const vScope = uu.vintage ? uu.vintage_scope || "all" : null;

  // ---- drag specs
  const artMove = (a, frame) => ({
    frame, locked: a.locked, select: { t: "art", id: a.id },
    make: (dx, dy) => {
      const sn = a.kind === "panel" ? { x: a.x + dx, y: a.y + dy } : snapPoint(Number(a.x) + dx, Number(a.y) + dy, frame);
      return { snap: { ...sn, frame }, mut: (c) => { const it = (c.art || []).find((i) => i.id === a.id); if (it) { it.x = Math.round(sn.x); it.y = Math.round(sn.y); } } };
    },
  });
  const pointMove = (key, x0, y0, apply, select) => ({
    frame: null, select,
    make: (dx, dy) => {
      const sn = snapPoint(x0 + dx, y0 + dy, null);
      return { snap: { ...sn, frame: null }, mut: (c) => apply(c, sn.x, sn.y) };
    },
  });
  const artScale = (a, frame, hx, hy) => ({
    frame, select: { t: "art", id: a.id },
    make: (dx, dy) => {
      const d0 = Math.hypot(hx, hy) || 1;
      const d1 = Math.hypot(hx + dx, hy + dy);
      const sc = clampN(Math.round(Number(a.scale || 1) * (d1 / d0) * 100) / 100, 0.2, 4);
      return { mut: (c) => { const it = (c.art || []).find((i) => i.id === a.id); if (it) it.scale = sc; } };
    },
  });
  const artRotate = (a, frame, hx, hy) => ({
    frame, select: { t: "art", id: a.id },
    make: (dx, dy) => {
      let r = (Math.atan2(hy + dy, hx + dx) * 180) / Math.PI + 90;
      if (r > 180) r -= 360;
      const snapR = Math.round(r / 15) * 15;
      if (Math.abs(r - snapR) < 3) r = snapR;
      return { mut: (c) => { const it = (c.art || []).find((i) => i.id === a.id); if (it) it.rotation = Math.round(r); } };
    },
  });
  const textEnd = (a, frame, hx, hy, which, hw) => ({
    frame, select: { t: "art", id: a.id },
    make: (dx, dy) => {
      const vx = hx + dx;
      const vy = hy + dy;
      let r = (Math.atan2(which === "r" ? vy : -vy, which === "r" ? vx : -vx) * 180) / Math.PI;
      if (Math.abs(r) < 3) r = 0;
      const sc = clampN(Math.round((Math.hypot(vx, vy) / (hw || 1)) * 100) / 100, 0.2, 4);
      return { mut: (c) => { const it = (c.art || []).find((i) => i.id === a.id); if (it) { it.rotation = Math.round(r); it.scale = sc; } } };
    },
  });
  const textBend = (a, frame, y0) => ({
    frame, select: { t: "art", id: a.id },
    make: (dx, dy) => {
      const [, ly] = rot(dx, dy, -Number(a.rotation || 0));
      const s = Number(a.scale || 1);
      const [, bh] = artBox({ ...a, curve: 0 });
      const ny = y0 + ly / s;
      const cv = clampN(Math.round((-(ny + bh / 2 + 14) / 40) * 100) / 100, -1, 1);
      return { mut: (c) => { const it = (c.art || []).find((i) => i.id === a.id); if (it) it.curve = Math.abs(cv) < 0.04 ? 0 : cv; } };
    },
  });
  const panelPoint = (a, frame, i) => ({
    frame, select: { t: "art", id: a.id },
    make: (dx, dy) => {
      const s = Number(a.scale || 1);
      const [lx, ly] = rot(dx, dy, -Number(a.rotation || 0));
      return { mut: (c) => { const it = (c.art || []).find((x) => x.id === a.id); if (it && it.points?.[i]) it.points[i] = [Math.round(a.points[i][0] + lx / s), Math.round(a.points[i][1] + ly / s)]; } };
    },
  });
  const stripeMove = (g, frame) => ({
    frame, select: { t: "stripe", id: g.id },
    make: (dx, dy) => {
      const H = frame == null ? TORSO_H : 160;
      return { mut: (c) => { const it = (c.stripe_groups || []).find((x) => x.id === g.id); if (it) it.pos = Math.round(clampN(Number(g.pos ?? 0.8) + dy / H, 0, 1) * 1000) / 1000; } };
    },
  });
  const stripeEdge = (g, frame, which) => ({
    frame, select: { t: "stripe", id: g.id },
    make: (dx, dy) => {
      const H = frame == null ? TORSO_H : 160;
      const i = which === "top" ? 0 : (g.bands || []).length - 1;
      const w0 = Number(g.bands?.[i]?.width || 1);
      const w = clampN(Math.round(which === "top" ? w0 - dy : w0 + dy), 1, 60);
      const dw = w - w0;
      return { mut: (c) => {
        const it = (c.stripe_groups || []).find((x) => x.id === g.id);
        if (!it || !it.bands?.[i]) return;
        it.bands[i].width = w;
        it.pos = Math.round(clampN(Number(g.pos ?? 0.8) + (which === "top" ? -dw / 2 : dw / 2) / H, 0, 1) * 1000) / 1000;
      } };
    },
  });
  const yokeDrag = () => ({
    frame: null, select: { t: "zone", k: "shoulder" },
    make: (dx, dy) => ({ mut: (c) => { c.yoke_depth = clampN(Math.round(Number(u.yoke_depth || 92) + dy), 60, 170); } }),
  });

  // ---- pieces
  const H = (cx, cy, spec, shape = "sq") => (shape === "sq"
    ? <rect x={cx - 5} y={cy - 5} width="10" height="10" className="ds-handle" onPointerDown={(e) => begin(e, spec)} />
    : <circle cx={cx} cy={cy} r="5.5" className={`ds-handle ${shape === "rot" ? "is-rot" : ""}`} onPointerDown={(e) => begin(e, spec)} />);

  const artItem = (a, frameSide) => {
    const x = Number(a.x || 0);
    const y = Number(a.y || 0);
    const s = Number(a.scale || 1);
    const r = Number(a.rotation || 0);
    const [bw, bh] = artBox(a);
    const selected = editable && isSel("art", a.id);
    const handles = [];
    if (selected && !a.locked) {
      if (a.kind === "text") {
        const hw = bw / 2;
        const [rx, ry] = rot(hw * s, 0, r);
        handles.push(<g key="tr">{H(x + rx, y + ry, textEnd(a, frameSide, rx, ry, "r", hw), "dot")}</g>);
        handles.push(<g key="tl">{H(x - rx, y - ry, textEnd(a, frameSide, -rx, -ry, "l", hw), "dot")}</g>);
        const by = -bh / 2 - 14 - Number(a.curve || 0) * 40;
        const [bx2, by2] = rot(0, by * s, r);
        handles.push(<g key="bend">{H(x + bx2, y + by2, textBend(a, frameSide, by), "rot")}</g>);
      } else if (a.kind === "panel") {
        (a.points || []).forEach((p, i) => {
          const [px, py] = rot(p[0] * s, p[1] * s, r);
          handles.push(<g key={`p${i}`}>{H(x + px, y + py, panelPoint(a, frameSide, i), "dot")}</g>);
        });
      } else {
        const [cxh, cyh] = rot((bw / 2) * s + 3, (bh / 2) * s + 3, r);
        handles.push(<g key="sc">{H(x + cxh, y + cyh, artScale(a, frameSide, cxh, cyh))}</g>);
        const [rxh, ryh] = rot(0, -(bh / 2) * s - 16, r);
        handles.push(<g key="ro">{H(x + rxh, y + ryh, artRotate(a, frameSide, rxh, ryh), "rot")}</g>);
      }
    }
    return (
      <g key={a.id}>
        <g clipPath={`url(#${clipId}-${frameSide == null ? "t" : `sf${frameSide}`})`} pointerEvents="none">
          <g transform={`translate(${x} ${y}) rotate(${r}) scale(${a.flip ? -s : s} ${s})`} opacity={Number(a.opacity ?? 1) < 1 ? Math.max(0.1, Number(a.opacity)) : undefined}>
            <ArtShape a={a} crest={crest} logo={logo} uid={`${uid}-${side}`} base={baseFor(a.side)} library={library} />
          </g>
        </g>
        {editable ? (
          <g transform={`translate(${x} ${y}) rotate(${r}) scale(${a.flip ? -s : s} ${s})`} className={`ds-art ${a.locked ? "is-locked" : ""}`} onPointerDown={(e) => begin(e, artMove(a, frameSide))}>
            {selected ? <rect x={-bw / 2 - 3} y={-bh / 2 - 3} width={bw + 6} height={bh + 6} fill="none" className="ds-art__box" /> : null}
            {a.kind === "panel" ? <path d={panelD(a.points)} fill="transparent" /> : <rect x={-bw / 2} y={-bh / 2} width={bw} height={bh} fill="transparent" />}
          </g>
        ) : null}
        {handles}
      </g>
    );
  };

  const crestPos = [200 + Number(uu.crest_x || 0) * 120, 196 + Number(uu.crest_y || 0) * 120];
  const cs = Number(uu.crest_scale || 1);
  const ns = Number(uu.number_scale || 1);
  const sns = Number(uu.sleeve_number_scale || 1);
  const pz = uu.pattern_zone || "body";
  const nameArc = uu.nameplate === "straight" ? 0 : Number(uu.name_arc ?? (uu.nameplate === "vertical-arch" ? 1.3 : 1));
  const ny = Number(uu.name_y || 0);
  const letter = [Number(uu.letter_x ?? 262), Number(uu.letter_y ?? 124)];
  const mark = Number.isFinite(Number(uu.chest_mark)) && Number(uu.chest_mark) >= 0 ? library[Number(uu.chest_mark)] : null;
  const crestOutline = uu.crest_outline_color && Number(uu.crest_outline_width || 0) > 0;
  const crestFilter = [crestOutline ? `url(#${clipId}-co)` : null, uu.crest_finish === "twill" ? `url(#${clipId}-tw)` : null, vScope === "crest" || uu.crest_finish === "felt" ? `url(#${clipId}-vint)` : null].filter(Boolean)[0];
  const ringD = { body: fp, back_body: fp, shoulder: yokeD(uu), sleeve: uu.sleeve_link === false ? (sleeveArm(side, -1) === "r" ? SLEEVE_L : SLEEVE_R) : `${SLEEVE_L} ${SLEEVE_R}`, sleeve2: sleeveArm(side, -1) === "l" ? SLEEVE_L : SLEEVE_R }[active];
  const ring = editable && ringD ? { d: ringD, clip: active === "shoulder" ? `url(#${clipId})` : undefined } : null;
  const drawing = editable && tool === "panel" && (side === "front" || side === "back");
  const groupsTorso = groups.filter((g) => g.zone === "body" || g.zone === "body_sleeves" || g.zone === side);

  const stripeHandles = (g, frame, y0) => {
    if (!editable || !isSel("stripe", g.id)) return null;
    const tot = stackTotal(g);
    const hx = frame == null ? 330 : 82;
    return (
      <g key={`h${g.id}`}>
        {H(hx, y0 - tot / 2, stripeEdge(g, frame, "top"))}
        {H(hx, y0, stripeMove(g, frame), "dot")}
        {H(hx, y0 + tot / 2, stripeEdge(g, frame, "bottom"))}
      </g>
    );
  };

  return (
    <svg ref={svgRef} className={`ds-jersey ${editable ? "is-editable" : ""} ${drawing ? "is-drawing" : ""} ${uu.cut === "goalie" ? "is-goalie" : ""}`} viewBox="0 0 400 440" xmlns="http://www.w3.org/2000/svg"
      onPointerMove={editable ? move : undefined} onPointerUp={editable ? end : undefined} onPointerCancel={editable ? end : undefined}
      onPointerDown={drawing && onDrawClick ? (e) => { const [x, y] = toSvg(e); onDrawClick(side, Math.round(x), Math.round(y)); } : undefined}>
      <defs>
        <clipPath id={clipId}><path d={ap} /></clipPath>
        <clipPath id={`${clipId}-t`}><path d={fp} /></clipPath>
        <clipPath id={`${clipId}-s-1`}><path d={SLEEVE_L} /></clipPath>
        <clipPath id={`${clipId}-s1`}><path d={SLEEVE_R} /></clipPath>
        {[-1, 1].map((s) => {
          const [cx, cy, ang] = SLEEVE_FRAME[s];
          return <clipPath key={s} id={`${clipId}-sf${s}`}><path d={s < 0 ? SLEEVE_L : SLEEVE_R} transform={`rotate(${-ang}) translate(${-cx} ${-cy})`} /></clipPath>;
        })}
        <clipPath id={`${clipId}-sl`}><path d={`${SLEEVE_L} ${SLEEVE_R}`} /></clipPath>
        <clipPath id={`${clipId}-pz`}>
          {pz === "upper" ? <rect x="0" y="0" width="400" height="205" /> : pz === "lower" ? <rect x="0" y="240" width="400" height="200" /> : pz === "hem" ? <rect x="0" y="330" width="400" height="110" /> : <rect x="0" y="0" width="400" height="440" />}
        </clipPath>
        <path id={`${clipId}-arc`} d="M104,206 Q200,150 296,206" />
        <path id={`${clipId}-narc`} d={`M120,${118 + ny} Q200,${118 + ny - 30 * nameArc} 280,${118 + ny}`} />
        <filter id={`${clipId}-grain`}><feTurbulence type="fractalNoise" baseFrequency="0.9" numOctaves="2" seed="4" /><feColorMatrix values="0 0 0 0 0.45  0 0 0 0 0.35  0 0 0 0 0.2  0 0 0 0.55 0" /></filter>
        <filter id={`${clipId}-vint`} x="-10%" y="-10%" width="120%" height="120%">
          <feTurbulence type="fractalNoise" baseFrequency="0.9" numOctaves="2" seed="7" result="t" />
          <feColorMatrix in="t" values="0 0 0 0 0.95  0 0 0 0 0.9  0 0 0 0 0.8  0 0 0 0.6 0" result="n" />
          <feComposite in="n" in2="SourceGraphic" operator="in" result="m" />
          <feMerge><feMergeNode in="SourceGraphic" /><feMergeNode in="m" /></feMerge>
        </filter>
        {crestOutline ? (
          <filter id={`${clipId}-co`} x="-20%" y="-20%" width="140%" height="140%">
            <feMorphology in="SourceAlpha" operator="dilate" radius={Number(uu.crest_outline_width || 2)} result="d" />
            <feFlood floodColor={uu.crest_outline_color} result="f" />
            <feComposite in="f" in2="d" operator="in" result="o" />
            <feMerge><feMergeNode in="o" /><feMergeNode in="SourceGraphic" /></feMerge>
          </filter>
        ) : null}
        <filter id={`${clipId}-tw`} x="-20%" y="-20%" width="140%" height="140%"><feDropShadow dx="2.5" dy="2.5" stdDeviation="0" floodColor="#000" floodOpacity="0.35" /></filter>
        <linearGradient id={`${clipId}-fold`} x1="0" x2="1">
          <stop offset="0" stopColor="#000" stopOpacity=".24" /><stop offset=".14" stopColor="#000" stopOpacity="0" />
          <stop offset=".34" stopColor="#fff" stopOpacity={glow} /><stop offset=".52" stopColor="#fff" stopOpacity="0" />
          <stop offset=".86" stopColor="#000" stopOpacity="0" /><stop offset="1" stopColor="#000" stopOpacity=".24" />
        </linearGradient>
        {[-1, 1].map((s) => (
          <linearGradient key={s} id={`${clipId}-arm${s}`} x1={s < 0 ? 0.12 : 0.88} y1=".3" x2={s < 0 ? 0.8 : 0.2} y2=".86">
            <stop offset="0" stopColor="#000" stopOpacity=".08" /><stop offset=".26" stopColor="#fff" stopOpacity={glow} />
            <stop offset=".55" stopColor="#fff" stopOpacity="0" /><stop offset="1" stopColor="#000" stopOpacity=".26" />
          </linearGradient>
        ))}
        <pattern id={`${clipId}-hatch`} width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="3" height="8" fill="rgba(7,18,51,.45)" /></pattern>
      </defs>
      <g clipPath={`url(#${clipId})`}>
        {[-1, 1].map((s) => {
          const arm = sleeveArm(side, s);
          const k = arm === "l" && uu.sleeve_link === false ? "sleeve2" : "sleeve";
          return <path key={s} d={s < 0 ? SLEEVE_L : SLEEVE_R} fill={armColor(uu, arm)} className={hl(k)} onClick={() => pick(k)} />;
        })}
        <path d={fp} fill={bodyFill} className={hl(side === "back" && uu.back_body ? "back_body" : "body")} onClick={() => pick(side === "back" && uu.back_body ? "back_body" : "body")} />
        <path d={yokeD(uu)} fill={uu.shoulder} className={hl("shoulder")} onClick={() => pick("shoulder")} />
        {uu.side_panels ? (
          <g clipPath={`url(#${clipId}-t)`} className={hl("side_panel_color")} onClick={() => pick("side_panel_color")}>
            <rect x="84" y="150" width="24" height="290" fill={uu.side_panel_color || uu.stripe_color} />
            <rect x="292" y="150" width="24" height="290" fill={uu.side_panel_color || uu.stripe_color} />
          </g>
        ) : null}
        {uu.hem_color ? <g clipPath={`url(#${clipId}-t)`} className={hl("hem_color")} onClick={() => pick("hem_color")}><rect x="0" y="392" width="400" height="50" fill={uu.hem_color} /></g> : null}
        <g filter={vScope === "stripes" ? `url(#${clipId}-vint)` : undefined}>
          {!custom ? (
            <>
              <SleeveBands u={uu} side={-1} onPick={pick} clipId={clipId} cls={hl("stripe_color")} />
              <SleeveBands u={uu} side={1} onPick={pick} clipId={clipId} cls={hl("stripe_color")} />
              {uu.waist_stripe ? (
                <g clipPath={`url(#${clipId}-t)`} className={hl("stripe_color")} onClick={() => pick("stripe_color")}>
                  <Bands u={uu} x0={0} y0={322} w={400} h={420} />
                </g>
              ) : null}
            </>
          ) : null}
        </g>
        {[-1, 1].map((s) => {
          const [cx, cy, ang] = SLEEVE_FRAME[s];
          const style = uu.cuff_style || "wide";
          const ep = uu.elbow_patch || "none";
          return (
            <g key={`cf${s}`} clipPath={`url(#${clipId}-s${s})`}>
              <g transform={`translate(${cx} ${cy}) rotate(${ang})`}>
                {ep !== "none" ? (
                  <g className={hl("elbow_patch_color")} onClick={() => pick("elbow_patch_color")}>
                    {ep === "oval" ? <ellipse cx="0" cy="-78" rx="28" ry="15" fill={uu.elbow_patch_color || uu.shoulder} />
                      : ep === "diamond" ? <path d="M0,-98 L26,-78 L0,-58 L-26,-78 Z" fill={uu.elbow_patch_color || uu.shoulder} />
                        : <rect x="-100" y="-90" width="200" height="24" fill={uu.elbow_patch_color || uu.shoulder} />}
                  </g>
                ) : null}
                {uu.cuff_color ? (
                  <g className={hl("cuff_color")} onClick={() => pick("cuff_color")}>
                    {style === "narrow" ? <rect x="-90" y="2" width="180" height="12" fill={uu.cuff_color} />
                      : style === "split" ? <><rect x="-90" y="-16" width="180" height="15" fill={uu.cuff_color} /><rect x="-90" y="-1" width="180" height="15" fill={uu.stripe_accent} /></>
                        : <rect x="-90" y="-16" width="180" height="30" fill={uu.cuff_color} />}
                  </g>
                ) : null}
              </g>
            </g>
          );
        })}
        <g clipPath={`url(#${pz === "sleeves" ? `${clipId}-sl` : pz === "all" ? clipId : `${clipId}-t`})`}>
          <g clipPath={`url(#${clipId}-pz)`}>
            <g transform={`translate(${200 + Number(uu.pattern_offset_x || 0) * 400} ${220 + Number(uu.pattern_offset_y || 0) * 440}) rotate(${Number(uu.pattern_rotation || 0)}) scale(${Number(uu.pattern_scale || 1)}) translate(-200 -220)`}
              opacity={Math.max(0.1, Math.min(1, Number(uu.pattern_opacity ?? 1)))}>
              <FlatExtras u={uu} clipId={clipId} side={side} crest={crest} logo={logo} uid={uid} part="pattern"
                editable={editable} selMotif={sel && sel.t === "motif" ? sel.i : null} onMotif={(i) => onSelect({ t: "motif", i })} />
            </g>
          </g>
        </g>
        <FlatExtras u={uu} clipId={clipId} side={side} crest={crest} logo={logo} uid={uid} part="details" onPatch={editable ? () => onSelect({ t: "patch" }) : null} />
        {uu.piping ? (
          <g pointerEvents="none" stroke={uu.piping_color || uu.stripe_accent} strokeWidth={Number(uu.piping_width || 2)} fill="none">
            <g clipPath={`url(#${clipId}-t)`}><path d={yokeD(uu, true)} /><path d="M86,152 L86,440 M314,152 L314,440" /></g>
          </g>
        ) : null}
        <g clipPath={`url(#${clipId}-t)`} filter={vScope === "stripes" ? `url(#${clipId}-vint)` : undefined}>
          {groupsTorso.map((g) => {
            const y0 = TORSO_TOP + Number(g.pos ?? 0.8) * TORSO_H;
            return (
              <g key={g.id} transform={`rotate(${Number(g.angle || 0)} 200 ${y0})`} className={`ds-hit ${isSel("stripe", g.id) ? "is-active" : ""}`}
                onPointerDown={editable && !g.locked ? (e) => begin(e, stripeMove(g, null)) : undefined}
                onClick={(e) => { e.stopPropagation(); onSelect({ t: "stripe", id: g.id }); }}>
                {stackBands(g, y0).map((r, i) => <rect key={i} x="-40" y={r.y} width="480" height={r.h} fill={r.color} />)}
              </g>
            );
          })}
        </g>
        {[-1, 1].map((s) => {
          const arm = sleeveArm(side, s);
          const [cx, cy, ang] = SLEEVE_FRAME[s];
          const gs = groups.filter((g) => g.zone === "sleeves" || g.zone === "body_sleeves" || g.zone === `sleeve_${arm}`);
          if (!gs.length) return null;
          return (
            <g key={`sg${s}`} clipPath={`url(#${clipId}-s${s})`} filter={vScope === "stripes" ? `url(#${clipId}-vint)` : undefined}>
              <g transform={`translate(${cx} ${cy}) rotate(${ang})`}>
                {gs.map((g) => {
                  const y0 = -150 + Number(g.pos ?? 0.8) * 160;
                  return (
                    <g key={g.id} transform={`rotate(${Number(g.angle || 0)} 0 ${y0})`} className={`ds-hit ${isSel("stripe", g.id) ? "is-active" : ""}`}
                      onPointerDown={editable && !g.locked ? (e) => begin(e, stripeMove(g, s)) : undefined}
                      onClick={(e) => { e.stopPropagation(); onSelect({ t: "stripe", id: g.id }); }}>
                      {stackBands(g, y0).map((r, i) => <rect key={i} x="-110" y={r.y} width="220" height={r.h} fill={r.color} />)}
                    </g>
                  );
                })}
              </g>
            </g>
          );
        })}
        {uu.vintage && vScope === "all" ? <rect x="0" y="0" width="400" height="440" filter={`url(#${clipId}-grain)`} opacity="0.35" pointerEvents="none" /> : null}
      </g>
      {/* collar */}
      <g className={hl("collar_color")} onClick={() => pick("collar_color")}>
        {side === "back" || uu.collar === "crew" || uu.collar === "mock" ? (
          <>
            <path d="M160,28 Q200,52 240,28 L236,24 Q200,44 164,24 Z M160,28 Q200,60 240,28 L240,36 Q200,68 160,36 Z" fill={uu.collar_color} />
            {uu.collar === "mock" ? <path d="M162,18 Q200,34 238,18 L240,30 Q200,48 160,30 Z" fill={uu.collar_color} /> : null}
          </>
        ) : uu.collar === "bib" ? (
          <path d="M156,28 L244,28 Q236,98 200,104 Q164,98 156,28 Z M172,30 Q178,82 200,86 Q222,82 228,30 Z" fill={uu.collar_color} fillRule="evenodd" />
        ) : uu.collar === "wishbone" ? (
          <>
            <path d="M160,28 L200,90 L240,28 L226,28 L200,68 L174,28 Z" fill={uu.collar_color} />
            <path d="M178,30 L200,64 L222,30 Z" fill={uu.collar_insert || uu.stripe_accent || uu.body} />
          </>
        ) : (
          <>
            <path d="M162,28 L200,84 L238,28 L226,28 L200,66 L174,28 Z" fill={uu.collar_color} />
            {(uu.laces || uu.collar === "laced-v" || uu.collar === "lace") ? (
              <g stroke={uu.stripe_accent || "#fff"} strokeWidth="2.5" strokeLinecap="round">
                <path d="M190,40 L210,52 M210,40 L190,52 M192,54 L208,64 M208,54 L192,64" />
                <path d="M200,66 q-10,14 -16,26 M200,66 q10,14 16,26" fill="none" />
              </g>
            ) : null}
          </>
        )}
      </g>
      {side === "back" && uu.fight_strap ? (
        <g className={hl("collar_color")} onClick={() => pick("collar_color")}>
          <rect x="190" y="410" width="20" height="26" rx="3" fill={uu.fight_strap_color || uu.collar_color} stroke="rgba(0,0,0,.35)" strokeWidth="1" />
          <path d="M193,416 H207 M193,430 H207" stroke="rgba(255,255,255,.45)" strokeWidth="1" strokeDasharray="2 2" />
        </g>
      ) : null}
      {side === "back" && showHidden && uu.collar_inscription ? (
        <text x="200" y="47" textAnchor="middle" fontFamily={FONT_FAMILY.serif} fontWeight="700" fontSize="7.5" fill={uu.number_color} className="ds-hidden-detail">{uu.collar_inscription}</text>
      ) : null}
      {side === "front" ? (
        <>
          {uu.front_text ? (
            <text fontFamily={font} fontWeight="900" fontSize={Math.max(22, Math.min(46, 300 / Math.max(1, String(uu.front_text).length)))} fill={uu.number_color} stroke={uu.number_outline} strokeWidth="5" paintOrder="stroke fill"
              textAnchor="middle" className={hl("number_color")} onClick={() => pick("number_color")}>
              <textPath href={`#${clipId}-arc`} startOffset="50%" textLength={Math.min(200, String(uu.front_text).length * 26)} lengthAdjust="spacingAndGlyphs">{String(uu.front_text).toUpperCase()}</textPath>
            </text>
          ) : uu.crest_hidden ? null : (
            <g className={editable ? "ds-art" : undefined}
              onPointerDown={editable ? (e) => begin(e, pointMove("crest", crestPos[0], crestPos[1], (c, x, y) => { c.crest_x = clampN(Math.round(((x - 200) / 120) * 100) / 100, -0.8, 0.8); c.crest_y = clampN(Math.round(((y - 196) / 120) * 100) / 100, -0.6, 0.9); }, { t: "crest" })) : undefined}>
              <g filter={crestFilter}>
                {mark ? (
                  <g transform={`translate(${crestPos[0]} ${crestPos[1]}) scale(${3.2 * cs})`}><ArtShape a={{ id: "chestmark", kind: mark.kind, ...libraryPayload(mark), fill: uu.number_color, stroke: uu.number_outline, stroke_width: 1.5 }} crest={crest} logo={logo} uid={`${uid}-cm`} base={uu.body} /></g>
                ) : <CrestInline crest={crest} logo={logo} x={crestPos[0]} y={crestPos[1]} size={130 * cs} id={`${uid}-${side}`} />}
              </g>
              {uu.crest_finish === "embroidered" ? <circle cx={crestPos[0]} cy={crestPos[1]} r={66 * cs} fill="none" stroke={uu.crest_outline_color || uu.number_outline} strokeWidth="2" strokeDasharray="4 3" pointerEvents="none" /> : null}
              {editable && isSel("crest") ? <rect x={crestPos[0] - 68 * cs} y={crestPos[1] - 68 * cs} width={136 * cs} height={136 * cs} className="ds-art__box" /> : null}
            </g>
          )}
          {uu.captain_letter && preview?.letter ? (
            <text x={letter[0]} y={letter[1]} textAnchor="middle" fontFamily={font} fontWeight="900" fontSize="30" fill={uu.number_color} stroke={uu.letter_outline || uu.number_outline} strokeWidth="4" paintOrder="stroke fill"
              className={editable ? `ds-art ${isSel("letter") ? "is-picked" : ""}` : undefined}
              onPointerDown={editable ? (e) => begin(e, pointMove("letter", letter[0], letter[1], (c, x, y) => { c.letter_x = clampN(Math.round(x), 100, 300); c.letter_y = clampN(Math.round(y), 60, 220); }, { t: "letter" })) : undefined}>{preview.letter}</text>
          ) : null}
          {uu.front_number && num ? (
            <text x={Number(uu.front_number_x ?? 200)} y={Number(uu.front_number_y ?? 290)} textAnchor="middle" dominantBaseline="central" fontFamily={font} fontWeight="900" fontSize={Number(uu.front_number_size || 38)}
              fill={uu.number_style === "hollow" ? "none" : uu.number_color} stroke={uu.number_outline} strokeWidth="4" paintOrder="stroke fill" className={editable ? "ds-art" : undefined}
              onPointerDown={editable ? (e) => begin(e, pointMove("fnum", Number(uu.front_number_x ?? 200), Number(uu.front_number_y ?? 290), (c, x, y) => { c.front_number_x = clampN(Math.round(x), 110, 290); c.front_number_y = clampN(Math.round(y), 130, 380); }, { t: "number" })) : undefined}>{num}</text>
          ) : null}
        </>
      ) : (
        <>
          {name ? (
            nameArc === 0 ? (
              <text x="200" y={118 + ny} textAnchor="middle" fontFamily={font} fontWeight="900" fontSize={Number(uu.name_size || 22)} letterSpacing={Number(uu.name_spacing ?? 2)} fill={uu.name_color} className={hl("name_color")} onClick={() => onSelect({ t: "name" })}>{name}</text>
            ) : (
              <text fontFamily={font} fontWeight="900" fontSize={Number(uu.name_size || 22)} fill={uu.name_color} textAnchor="middle" letterSpacing={Number(uu.name_spacing ?? 2)} className={hl("name_color")} onClick={() => onSelect({ t: "name" })}>
                <textPath href={`#${clipId}-narc`} startOffset="50%">{name}</textPath>
              </text>
            )
          ) : null}
          {num ? (
            <g transform={`translate(200 ${268 + Number(uu.number_y || 0)}) scale(${ns}) translate(-200 -268)`} onClick={() => onSelect({ t: "number" })}>
              <FlatNumber u={uu} num={num} font={font} cls={hl("number_color")} onPick={() => {}} clipId={clipId} />
            </g>
          ) : null}
          {num && uu.sleeve_numbers !== false ? [[78, -62], [322, 62]].map(([x, a]) => (
            <text key={x} x={x} y={110 + Number(uu.sleeve_number_y || 0)} textAnchor="middle" fontFamily={font} fontWeight="900" fontSize={22 * sns} fill={uu.number_style === "hollow" ? "none" : uu.number_color} stroke={uu.number_outline} strokeWidth="3" paintOrder="stroke fill"
              transform={`rotate(${a} ${x} ${110 + Number(uu.sleeve_number_y || 0)})`} className="ds-hit" onClick={() => onSelect({ t: "snum" })}>{num}</text>
          )) : null}
        </>
      )}
      {/* artwork: this view's items, then each sleeve's items in the sleeve frame */}
      <g clipPath={editable ? undefined : `url(#${clipId})`}>
        {art.filter((a) => a.side === side).map((a) => artItem(a, null))}
        {[-1, 1].map((s) => {
          const arm = sleeveArm(side, s);
          const items = art.filter((a) => a.side === `sleeve_${arm}`);
          if (!items.length) return null;
          const [cx, cy, ang] = SLEEVE_FRAME[s];
          return <g key={`as${s}`} transform={`translate(${cx} ${cy}) rotate(${ang})`}>{items.map((a) => artItem(a, s))}</g>;
        })}
      </g>
      {/* stripe and yoke handles */}
      {groupsTorso.map((g) => stripeHandles(g, null, TORSO_TOP + Number(g.pos ?? 0.8) * TORSO_H))}
      {[-1, 1].map((s) => {
        const arm = sleeveArm(side, s);
        const gs = groups.filter((g) => (g.zone === "sleeves" || g.zone === "body_sleeves" || g.zone === `sleeve_${arm}`) && isSel("stripe", g.id));
        if (!gs.length || !editable) return null;
        const [cx, cy, ang] = SLEEVE_FRAME[s];
        return <g key={`sh${s}`} transform={`translate(${cx} ${cy}) rotate(${ang})`}>{gs.map((g) => stripeHandles(g, s, -150 + Number(g.pos ?? 0.8) * 160))}</g>;
      })}
      {editable && sel && sel.t === "zone" && sel.k === "shoulder" ? H(200, Number(uu.yoke_depth || 92) + ((uu.yoke_shape || "square") === "pointed" ? 26 : (uu.yoke_shape === "rounded" ? 10 : uu.yoke_shape === "full" ? 30 : 0)), yokeDrag(), "dot") : null}
      {/* worn view: what pants and gloves cover */}
      {worn ? (
        <g pointerEvents="none" className="ds-worn">
          <g clipPath={`url(#${clipId}-t)`}><rect x="0" y="372" width="400" height="80" fill={`url(#${clipId}-hatch)`} /></g>
          {[-1, 1].map((s) => {
            const [cx, cy, ang] = SLEEVE_FRAME[s];
            return <g key={`w${s}`} clipPath={`url(#${clipId}-s${s})`}><g transform={`translate(${cx} ${cy}) rotate(${ang})`}><rect x="-90" y="-34" width="180" height="60" fill={`url(#${clipId}-hatch)`} /></g></g>;
          })}
          <text x="200" y="398" textAnchor="middle" className="ds-worn__label">tucked into the pants</text>
        </g>
      ) : null}
      {/* panel being drawn */}
      {drawing && drawPts && drawPts.length ? (
        <g pointerEvents="none">
          <polyline points={drawPts.map((p) => p.join(",")).join(" ")} className="ds-draw" />
          {drawPts.map((p, i) => <circle key={i} cx={p[0]} cy={p[1]} r="4" className="ds-draw__pt" />)}
        </g>
      ) : null}
      {/* snap feedback */}
      {live && live.snap && live.snap.line ? (live.snap.frame == null
        ? <line x1="200" x2="200" y1="20" y2="420" className="ds-guide" />
        : (() => { const [cx, cy, ang] = SLEEVE_FRAME[live.snap.frame]; return <g transform={`translate(${cx} ${cy}) rotate(${ang})`}><line x1="0" x2="0" y1="-160" y2="20" className="ds-guide" /></g>; })()) : null}
      {live && live.snap && live.snap.dot ? (live.snap.frame == null
        ? <g className="ds-snap"><circle cx={live.snap.dot[0]} cy={live.snap.dot[1]} r="7" /><text x={live.snap.dot[0]} y={live.snap.dot[1] - 12} textAnchor="middle">{live.snap.label}</text></g>
        : (() => { const [cx, cy, ang] = SLEEVE_FRAME[live.snap.frame]; return <g transform={`translate(${cx} ${cy}) rotate(${ang})`} className="ds-snap"><circle cx={live.snap.dot[0]} cy={live.snap.dot[1]} r="7" /></g>; })()) : null}
      <g pointerEvents="none">
        <path d={SLEEVE_L} fill={`url(#${clipId}-arm-1)`} />
        <path d={SLEEVE_R} fill={`url(#${clipId}-arm1)`} />
        <path d={fp} fill={`url(#${clipId}-fold)`} />
        <path d="M84,152 Q104,178 100,214 M316,152 Q296,178 300,214" fill="none" stroke="#000" strokeOpacity=".2" strokeWidth="3" strokeLinecap="round" />
        <path d={ap} fill="none" stroke="#071233" strokeWidth="5" strokeLinejoin="round" />
        {ring ? <g clipPath={ring.clip}><path d={ring.d} fill="none" className="ds-ring" /></g> : null}
      </g>
    </svg>
  );
}

// ------------------------------------------------------------------ Jersey Studio
// Top bar (slot + uniform name), left Add / Layers / Jersey tabs, the editable front and back in
// the middle with a canvas toolbar (select, draw panel, mirror, centre, zoom, fit, worn view),
// and on the right only the controls for whatever is selected.
const SIDE_LABEL = Object.fromEntries(ART_SIDES);
const ZONE_NAME = { body: "Body", front: "Front", back: "Back", body_sleeves: "Body + sleeves", sleeves: "Sleeves", sleeve_r: "Right sleeve", sleeve_l: "Left sleeve" };
const artLabel = (a) => (a.kind === "text" ? `“${a.text}”` : a.kind === "panel" ? "drawn panel" : a.kind === "mark" ? "secondary mark" : a.kind);
const HEX6 = /^#[0-9a-f]{6}$/i;

function mapColors(uu, fn) {
  Object.keys(uu).forEach((k) => { if (typeof uu[k] === "string" && HEX6.test(uu[k])) uu[k] = fn(uu[k].toUpperCase()); });
  uu.stripe_groups = (uu.stripe_groups || []).map((g) => ({ ...g, bands: (g.bands || []).map((b) => ({ ...b, color: HEX6.test(b.color || "") ? fn(String(b.color).toUpperCase()) : b.color })) }));
  uu.art = (uu.art || []).map((it) => {
    const o = { ...it };
    ["fill", "stroke", "color3", "color4", "backing_color"].forEach((k) => { if (HEX6.test(o[k] || "")) o[k] = fn(String(o[k]).toUpperCase()); });
    return o;
  });
  return uu;
}

function colorUsage(u, hex) {
  if (!u || !hex) return [];
  const H = hex.toUpperCase();
  const out = [];
  Object.entries(u).forEach(([k, v]) => { if (typeof v === "string" && v.toUpperCase() === H) out.push(ZONE_LABEL[k] || k.replace(/_/g, " ")); });
  (u.stripe_groups || []).forEach((g, i) => (g.bands || []).forEach((b, j) => { if (String(b.color).toUpperCase() === H) out.push(`${ZONE_NAME[g.zone] || g.zone} stripe ${i + 1}, band ${j + 1}`); }));
  (u.art || []).forEach((a) => ["fill", "stroke"].forEach((k) => { if (String(a[k] || "").toUpperCase() === H) out.push(`${SIDE_LABEL[a.side] || a.side} ${artLabel(a)} ${k === "fill" ? "fill" : "outline"}`); }));
  return out;
}

const BACKDROP_KEY = "ds-backdrop";
/** The stage backdrop is a viewing choice, so it lives in this browser and never in the save. */
function useBackdrop() {
  const [pick, setPick] = useState(() => { try { return localStorage.getItem(BACKDROP_KEY) || "auto"; } catch { return "auto"; } });
  const set = (k) => {
    setPick(k);
    try { localStorage.setItem(BACKDROP_KEY, k); } catch { /* private window */ }
  };
  return [pick, set];
}

function JerseyStudio({
  ident, options, canEdit, edit, slot, setSlot, crest, logo, preview, setPreview, is3D, spin, pixel, stageRef,
  myGame, hits, titles = 0, versions = [], onLocker,
}) {
  const [sel, setSel] = useState({ t: "zone", k: "body", idle: true });
  const [leftTab, setLeftTab] = useState("add");
  const [addSide, setAddSide] = useState("front");
  const [swapA, setSwapA] = useState(null);
  const [tool, setTool] = useState("select");
  const [draft, setDraft] = useState(null);
  const [zoom, setZoom] = useState({ z: 1, x: 0, y: 0 });
  const [worn, setWorn] = useState(false);
  const [showHidden, setShowHidden] = useState(false);
  const [view3d, setView3d] = useState("front");
  const [place3d, setPlace3d] = useState(false);
  const [scope, setScope] = useState("jersey");
  const [restoreV, setRestoreV] = useState("");
  const [colorPick, setColorPick] = useState(null);
  const [iconFor, setIconFor] = useState(false);
  const [backdrop, setBackdrop] = useBackdrop();
  const zoomRef = useRef(null);

  const u = ident.uniforms?.[slot] || null;
  const field = sel.t === "zone" ? sel.k : null;
  const setField = (k) => setSel({ t: "zone", k });
  const library = ident.art_library || [];
  const named = (ident.named_colors && ident.named_colors.length) ? ident.named_colors : [
    { name: `${ident.nickname || "Club"} primary`, hex: ident.colors.primary }, { name: `${ident.nickname || "Club"} secondary`, hex: ident.colors.secondary },
    { name: `${ident.nickname || "Club"} accent`, hex: ident.colors.accent }, { name: "Neutral", hex: ident.colors.neutral },
  ];
  const palette = [...named.map((n) => n.hex), ...EXTRA_SWATCHES.filter((c) => !named.some((n) => n.hex.toUpperCase() === c))];
  const nameOf = (hex) => (named.find((n) => n.hex.toUpperCase() === String(hex || "").toUpperCase()) || {}).name;

  const editU = (fn) => edit((d) => { d.uniforms[slot] = { ...(d.uniforms[slot] || seedUniform(slot, d)) }; fn(d.uniforms[slot]); });
  const setU = (k, v) => editU((uu) => { uu[k] = v; });
  const selArt = sel.t === "art" ? (u?.art || []).find((a) => a.id === sel.id) : null;
  const selGroup = sel.t === "stripe" ? (u?.stripe_groups || []).find((g) => g.id === sel.id) : null;
  const setArt = (id, patch) => editU((uu) => { uu.art = (uu.art || []).map((a) => (a.id === id ? { ...a, ...(typeof patch === "function" ? patch(a) : patch) } : a)); });
  const addArt = (a) => { editU((uu) => { uu.art = [...(uu.art || []), a].slice(-24); }); setSel({ t: "art", id: a.id }); };
  const removeArt = (id) => { editU((uu) => { uu.art = (uu.art || []).filter((a) => a.id !== id); }); setField("body"); };
  const reorderArt = (id, dir) => editU((uu) => {
    const arr = [...(uu.art || [])];
    const i = arr.findIndex((a) => a.id === id);
    const j = i + dir;
    if (i < 0 || j < 0 || j >= arr.length) return;
    [arr[i], arr[j]] = [arr[j], arr[i]];
    uu.art = arr;
  });
  const setGroup = (id, fn) => editU((uu) => { uu.stripe_groups = (uu.stripe_groups || []).map((g) => (g.id === id ? fn(clone(g)) : g)); });
  const addGroup = (zone, bands) => {
    const g = { id: newId("g"), zone, pos: zone.startsWith("sleeve") || zone === "sleeves" ? 0.62 : 0.8, angle: 0, bands: bands || [{ color: u.stripe_color, width: 14, gap: 4 }, { color: u.stripe_accent, width: 5, gap: 0 }] };
    editU((uu) => { uu.stripe_groups = [...(uu.stripe_groups || []), g].slice(-8); });
    setSel({ t: "stripe", id: g.id });
    return g;
  };
  const copyGroup = (g, zone, nudge = 0) => {
    const c = { ...clone(g), id: newId("g"), zone, pos: Math.max(0, Math.min(1, Number(g.pos || 0) + nudge)) };
    editU((uu) => { uu.stripe_groups = [...(uu.stripe_groups || []), c].slice(-8); });
    setSel({ t: "stripe", id: c.id });
  };
  const convertStripes = () => {
    const gs = presetToGroups(u);
    editU((uu) => { uu.stripe_groups = gs; });
    if (gs[0]) setSel({ t: "stripe", id: gs[0].id });
  };
  const saveToLibrary = (item) => edit((d) => { d.art_library = [...(d.art_library || []), item].slice(-12); });
  const usedColors = useMemo(() => {
    if (!u) return [];
    const set = new Set();
    Object.entries(u).forEach(([k, v]) => { if (typeof v === "string" && HEX6.test(v) && k !== "pattern_color") set.add(v.toUpperCase()); });
    (u.stripe_groups || []).forEach((g) => (g.bands || []).forEach((b) => b.color && set.add(String(b.color).toUpperCase())));
    (u.art || []).forEach((a) => ["fill", "stroke", "color3", "color4"].forEach((k) => a[k] && a[k] !== "none" && set.add(String(a[k]).toUpperCase())));
    return [...set].slice(0, 16);
  }, [u]);
  const swapColors = (a, b) => editU((uu) => mapColors(uu, (v) => (v === a ? b : v === b ? a : v)));
  const recolorNamed = (idx, hex) => {
    const from = String(named[idx].hex).toUpperCase();
    const to = hex.toUpperCase();
    edit((d) => {
      d.named_colors = named.map((n, i) => (i === idx ? { ...n, hex: to } : n));
      const slots = scope === "all" ? SLOTS.filter((k) => d.uniforms?.[k] && (k === slot || !d.uniforms[k].independent_colors)) : [slot];
      slots.forEach((k) => { d.uniforms[k] = mapColors({ ...d.uniforms[k] }, (v) => (v === from ? to : v)); });
    });
  };

  // keyboard: nudge / delete art, finish or cancel a drawn panel
  useEffect(() => {
    const onKey = (e) => {
      const tag = String(e.target?.tagName || "").toLowerCase();
      if (["input", "textarea", "select"].includes(tag)) return;
      if (tool === "panel") {
        if (e.key === "Enter") { e.preventDefault(); finishPanel(); }
        if (e.key === "Escape") { setDraft(null); setTool("select"); }
        return;
      }
      if (sel.t !== "art" || !selArt || selArt.locked) return;
      const step = e.shiftKey ? 10 : 2;
      const mv = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] }[e.key];
      if (mv) {
        e.preventDefault();
        setArt(sel.id, (a) => ({ x: Number(a.x) + mv[0], y: Number(a.y) + mv[1] }));
      } else if (e.key === "Delete" || e.key === "Backspace") {
        e.preventDefault();
        removeArt(sel.id);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  const onDrawClick = (side, x, y) => setDraft((d) => (d && d.side === side ? { side, pts: [...d.pts, [x, y]] } : { side, pts: [[x, y]] }));
  function finishPanel() {
    if (!draft || draft.pts.length < 3) { setDraft(null); setTool("select"); return; }
    const cx = Math.round(draft.pts.reduce((t, p) => t + p[0], 0) / draft.pts.length);
    const cy = Math.round(draft.pts.reduce((t, p) => t + p[1], 0) / draft.pts.length);
    addArt({ id: newId("p"), kind: "panel", side: draft.side, x: cx, y: cy, points: draft.pts.map((p) => [p[0] - cx, p[1] - cy]), fill: ident.colors.accent, stroke: "none", stroke_width: 0, scale: 1, rotation: 0, flip: false });
    setDraft(null);
    setTool("select");
  }

  const zoomAt = (z, px, py) => {
    const host = zoomRef.current?.parentElement?.getBoundingClientRect();
    if (!host) return;
    const nz = Math.max(1, Math.min(4, z));
    if (nz === 1) { setZoom({ z: 1, x: 0, y: 0 }); return; }
    setZoom({ z: nz, x: host.width / 2 - px * nz, y: host.height / 2 - py * nz });
  };
  const onDouble = (e) => {
    const r = zoomRef.current?.getBoundingClientRect();
    if (!r) return;
    zoomAt(zoom.z >= 2 ? 1 : 2.4, (e.clientX - r.left) / zoom.z, (e.clientY - r.top) / zoom.z);
  };
  const zoomStep = (dz) => {
    const host = zoomRef.current?.parentElement?.getBoundingClientRect();
    if (!host) return;
    const cx = (host.width / 2 - zoom.x) / zoom.z;
    const cy = (host.height / 2 - zoom.y) / zoom.z;
    zoomAt(zoom.z + dz, cx, cy);
  };

  const mirrorSel = () => {
    if (selArt) {
      if (selArt.side.startsWith("sleeve")) addArt({ ...clone(selArt), id: newId("a"), side: selArt.side === "sleeve_l" ? "sleeve_r" : "sleeve_l" });
      else addArt({ ...clone(selArt), id: newId("a"), x: 400 - Number(selArt.x), rotation: -Number(selArt.rotation || 0), flip: !selArt.flip });
    } else if (selGroup) {
      const z = { sleeve_l: "sleeve_r", sleeve_r: "sleeve_l", front: "back", back: "front" }[selGroup.zone];
      if (z) copyGroup(selGroup, z);
    }
  };
  const centreSel = () => {
    if (selArt) setArt(selArt.id, { x: selArt.side.startsWith("sleeve") ? 0 : 200 });
    else if (sel.t === "crest") setU("crest_x", 0);
    else if (sel.t === "letter") setU("letter_x", 200);
  };

  const swatches = (value, onPick, none = null) => (
    <div className="ds-swatches ds-swatches--sm">
      {palette.map((c, i) => <button key={`${c}-${i}`} type="button" style={{ background: c }} title={nameOf(c) || c} className={String(value || "").toUpperCase() === c.toUpperCase() ? "is-on" : ""} onClick={() => onPick(c)} aria-label={nameOf(c) || c} />)}
      <label className="ds-swatches__custom"><input type="color" value={HEX6.test(value || "") ? value : "#000000"} onChange={(e) => onPick(e.target.value.toUpperCase())} />+</label>
      {none ? <button type="button" className={`ds-none ${!value || value === "none" ? "is-on" : ""}`} onClick={() => onPick(none === "empty" ? "" : "none")} title="None">∅</button> : null}
    </div>
  );
  const slider = (label, value, lo, hi, step, onChange) => (
    <label className="ds-row ds-row--slider"><span>{label}</span><input type="range" min={lo} max={hi} step={step} value={Number(value)} onChange={(e) => onChange(Number(e.target.value))} /><code>{Number(value).toFixed(step < 1 ? 2 : 0)}</code></label>
  );
  const check = (label, checked, onChange) => <label className="ds-check"><input type="checkbox" checked={!!checked} onChange={(e) => onChange(e.target.checked)} /><span>{label}</span></label>;
  const sec = (title, body, open = false) => <details className="js-sec" open={open}><summary>{title}</summary><div className="js-sec__body">{body}</div></details>;

  if (!u) {
    return (
      <div className="js">
        <header className="js-top">
          <div className="js-slots">{SLOTS.map((k) => <button key={k} type="button" className={`${slot === k ? "is-on" : ""} ${ident.uniforms?.[k] ? "" : "is-empty"}`} onClick={() => setSlot(k)}>{SLOT_META[k].label}</button>)}</div>
        </header>
        <div className="js-empty">
          <p>No {SLOT_META[slot].label} jersey yet.{OUTDOOR.has(slot) ? " Outdoor sets lean throwback: cream base, laces, serif numbers." : ""}</p>
          <button type="button" className="ds-unveil" disabled={!canEdit} onClick={() => edit((d) => { d.uniforms[slot] = seedUniform(slot, d); })}>Start this jersey</button>
        </div>
      </div>
    );
  }

  // ---- layers
  const layers = [
    ...[...(u.art || [])].map((a, i) => ({ key: a.id, s: { t: "art", id: a.id }, name: `${SIDE_LABEL[a.side] || a.side} · ${artLabel(a)}`, sw: a.fill, art: a, locked: a.locked, hidden: a.hidden, i })).reverse(),
    ...(u.stripe_groups || []).map((g, i) => ({ key: g.id, s: { t: "stripe", id: g.id }, name: `${ZONE_NAME[g.zone] || g.zone} · stripe ${i + 1}`, bands: g.bands, group: g, locked: g.locked, hidden: g.hidden })),
    !u.crest_hidden && !u.front_text ? { key: "crest", s: { t: "crest" }, name: Number(u.chest_mark ?? -1) >= 0 ? "Front · chest mark" : "Front · crest" } : null,
    u.captain_letter ? { key: "letter", s: { t: "letter" }, name: "Front · captain letter" } : null,
    u.front_number ? { key: "fnum", s: { t: "number" }, name: "Front · small number" } : null,
    { key: "name", s: { t: "name" }, name: "Back · nameplate" },
    { key: "num", s: { t: "number" }, name: "Back · player number" },
    u.sleeve_numbers !== false ? { key: "snum", s: { t: "snum" }, name: "Sleeves · numbers" } : null,
    (u.shoulder_patch || "none") !== "none" ? { key: "patch", s: { t: "patch" }, name: "Shoulders · patch" } : null,
    { key: "yoke", s: { t: "zone", k: "shoulder" }, name: "Shoulders · yoke" },
    { key: "body", s: { t: "zone", k: "body" }, name: "Body" },
  ].filter(Boolean);
  const isSelRow = (s) => s.t === sel.t && (s.id == null || s.id === sel.id) && (s.k == null || s.k === sel.k);

  const inspectTitle = {
    zone: `Paint · ${ZONE_LABEL[field] || field}`, crest: "Crest", letter: "Captain letter", number: "Numbers", name: "Nameplate",
    snum: "Sleeve numbers", patch: "Shoulder patch", stripe: "Stripe group", art: selArt ? `${SIDE_LABEL[selArt.side]} · ${artLabel(selArt)}` : "Artwork", motif: "Pattern star",
  }[sel.t] || "Selection";
  const zoneValue = (k) => (k === "sleeve2" ? u.sleeve2 || u.sleeve : u[k]);
  const crestDist = Math.hypot(Number(u.letter_x ?? 262) - (200 + Number(u.crest_x || 0) * 120), Number(u.letter_y ?? 124) - (196 + Number(u.crest_y || 0) * 120));

  const perms = [
    ["Swap 1↔2", { [ident.colors.primary]: ident.colors.secondary, [ident.colors.secondary]: ident.colors.primary }],
    ["Swap 1↔4", { [ident.colors.primary]: ident.colors.neutral, [ident.colors.neutral]: ident.colors.primary }],
    ["Swap 2↔3", { [ident.colors.secondary]: ident.colors.accent, [ident.colors.accent]: ident.colors.secondary }],
    ["Rotate", { [ident.colors.primary]: ident.colors.secondary, [ident.colors.secondary]: ident.colors.accent, [ident.colors.accent]: ident.colors.primary }],
  ].map(([label, m]) => {
    const mm = Object.fromEntries(Object.entries(m).map(([k, v]) => [k.toUpperCase(), v.toUpperCase()]));
    return [label, mm, mapColors(clone(u), (v) => mm[v] || v)];
  });
  const vSel = versions.find((v) => String(v.version) === String(restoreV));
  const stage = backdropFor(backdrop, u, ident.colors);
  const hard = readability(u);
  const thumb = (tu, key) => <JerseyFlat u={tu} side="front" crest={crest} logo={logo} preview={preview} uid={key} library={library} />;
  const shine = slider("Shine", shineOf(u), 0, 100, 1, (v) => setU("fabric_roughness", roughnessFrom(v)));

  return (
    <div className="js">
      <header className="js-top">
        <div className="js-slots">
          {SLOTS.map((k) => (
            <button key={k} type="button" className={`${slot === k ? "is-on" : ""} ${ident.uniforms?.[k] ? "" : "is-empty"} ${myGame && myGame.key === k ? "is-picked" : ""}`} onClick={() => { setSlot(k); setSel({ t: "zone", k: "body", idle: true }); }}>
              <i style={{ background: ident.uniforms?.[k]?.body || "transparent" }} />{SLOT_META[k].label}
            </button>
          ))}
        </div>
        <input className="js-kitname" maxLength={24} placeholder={`Name this ${SLOT_META[slot].label.toLowerCase()} uniform`} value={u.kit_name || ""} onChange={(e) => setU("kit_name", e.target.value.replace(/[^A-Za-z0-9 .&'#-]/g, ""))} />
        {myGame && myGame.status !== "final" && OUTDOOR.has(myGame.key) && slot !== myGame.key ? (
          <button type="button" className="js-request" onClick={() => setSlot(myGame.key)}>League request: {myGame.title} jersey →</button>
        ) : null}
        <button type="button" className="ds-tool" onClick={onLocker}>Locker</button>
      </header>
      <div className="js-body">
        <aside className="js-left">
          <div className="js-tabs">{[["add", "Add"], ["layers", "Layers"], ["jersey", "Jersey"]].map(([k, l]) => <button key={k} type="button" className={leftTab === k ? "is-on" : ""} onClick={() => setLeftTab(k)}>{l}</button>)}</div>
          {leftTab === "add" && (
            <div className="js-add">
              <span className="ds-label">Place new pieces on</span>
              <Chips value={addSide} options={ART_SIDES.map(([k]) => k)} labels={SIDE_LABEL} onPick={setAddSide} />
              <div className="js-addgrid">
                {[
                  ["Stripe", () => addGroup(addSide.startsWith("sleeve") ? addSide : addSide === "front" || addSide === "back" ? "body" : "body")],
                  ["Shape", () => { setTool("panel"); setDraft(null); }],
                  ["Text", () => addArt(newArt("text", addSide, ident.colors))],
                  ["Crest", () => addArt(newArt("crest", addSide, ident.colors))],
                  ["Star", () => addArt(newArt("star", addSide, ident.colors))],
                  ["Icon", () => { setIconFor(true); }],
                  ["Pixel art", () => addArt(newArt("pixel", addSide, ident.colors))],
                  ["Number", () => { setU("front_number", true); setSel({ t: "number" }); }],
                  ["Patch", () => { if ((u.shoulder_patch || "none") === "none") setU("shoulder_patch", "crest"); setSel({ t: "patch" }); }],
                  ["Pattern", () => { setLeftTab("jersey"); setField("body"); }],
                ].map(([label, fn]) => <button key={label} type="button" className="js-addbtn" disabled={!canEdit} onClick={fn}>+ {label}</button>)}
              </div>
              {iconFor ? <IconPicker compact onPick={(ic) => { addArt(newArt("icon", addSide, ident.colors, { icon: ic })); setIconFor(false); }} /> : null}
              <span className="ds-label">Stripe sets · hem and sleeves</span>
              <div className="ds-kits">
                {STRIPE_SETS.map((st) => (
                  <button key={st.key} type="button" disabled={!canEdit} title={`Use ${st.label} stripes`} onClick={() => { const gs = st.build(u, ident.colors); editU((uu) => { uu.stripe_groups = gs; }); setSel({ t: "stripe", id: gs[0].id }); }}>
                    {thumb({ ...u, art: [], stripe_groups: st.build(u, ident.colors) }, `st-${st.key}`)}
                    <span>{st.label}</span>
                  </button>
                ))}
                {(u.stripe_groups || []).length ? <button type="button" className="is-clear" disabled={!canEdit} onClick={() => { editU((uu) => { uu.stripe_groups = []; }); setField("body"); }}><b>×</b><span>Remove</span></button> : null}
              </div>
              <span className="ds-label">Ready-made shapes · {SIDE_LABEL[addSide]}</span>
              <div className="js-shapes">
                {SHAPES.map((sh) => (
                  <button key={sh.key} type="button" disabled={!canEdit} title={`Add ${sh.label}`} onClick={() => {
                    const base = addSide.startsWith("sleeve") ? armColor(u, addSide.slice(-1)) : addSide === "back" && u.back_body ? u.back_body : u.body;
                    const inks = inksOn(base, ident.colors);
                    // the yoke runs down the sleeve, so sleeve pieces have to show on both colours
                    const [a, b = a] = addSide.startsWith("sleeve") ? [...inks].sort((p, q) => Number(contrastRatio(q, u.shoulder) >= 1.8) - Number(contrastRatio(p, u.shoulder) >= 1.8)) : inks;
                    const items = sh.make(addSide, a, b);
                    editU((uu) => { uu.art = [...(uu.art || []), ...items].slice(-24); });
                    setSel({ t: "art", id: items[items.length - 1].id });
                  }}>
                    <svg viewBox={shapeBox(sh)} aria-hidden="true">{sh.make("front", "#071233", "#2f7de1").map((a) => <path key={a.id} d={panelD(a.points)} fill={a.fill} transform={`translate(${a.x} ${a.y}) rotate(${a.rotation}) scale(${a.scale})`} />)}</svg>
                    <span>{sh.label}</span>
                  </button>
                ))}
              </div>
              <span className="ds-label">Quick pieces</span>
              <div className="js-addgrid">
                <button type="button" className="js-addbtn" disabled={!canEdit} onClick={() => addGroup("sleeve_l", [{ color: "#0B0B0B", width: 7, gap: 0 }])}>Tribute band</button>
                <button type="button" className="js-addbtn" disabled={!canEdit} onClick={() => addArt(newArt("text", "back", ident.colors, { text: "AB", size: 12, y: 64, stroke: "none", stroke_width: 0 }))}>Tribute initials</button>
                <button type="button" className="js-addbtn" disabled={!canEdit || !titles} title={titles ? "" : "No titles in this save yet"} onClick={() => {
                  const n = Math.min(8, titles);
                  editU((uu) => {
                    const cy = 196 + Number(uu.crest_y || 0) * 120 - 76 * Number(uu.crest_scale || 1);
                    const stars = Array.from({ length: n }, (_, i) => ({ ...newArt("star", "front", ident.colors), id: newId("t"), x: 200 + (i - (n - 1) / 2) * 16, y: cy, scale: 0.32 }));
                    uu.art = [...(uu.art || []), ...stars].slice(-24);
                  });
                }}>Title stars{titles ? ` (${titles})` : ""}</button>
              </div>
              {library.length ? (
                <>
                  <span className="ds-label">Franchise library</span>
                  <div className="ds-library">
                    {library.map((it, i) => (
                      <button key={`${it.name}-${i}`} type="button" title={`Use ${it.name}`} onClick={() => {
                        if (it.kind === "stripes") { const g = { ...clone(it.group), id: newId("g") }; editU((uu) => { uu.stripe_groups = [...(uu.stripe_groups || []), g].slice(-8); }); setSel({ t: "stripe", id: g.id }); }
                        else if (it.kind === "numbers") editU((uu) => Object.assign(uu, it.bundle || {}));
                        else addArt(newArt(it.kind, addSide, ident.colors, libraryPayload(it)));
                      }}>
                        {it.kind === "stripes" ? <span className="ds-groupsw is-big">{(it.group?.bands || []).map((b, j) => <i key={j} style={{ background: b.color, height: Math.max(2, Math.min(10, b.width / 3)) }} />)}</span>
                          : it.kind === "numbers" ? <span className="js-numthumb" style={{ color: it.bundle?.number_color, WebkitTextStroke: `1.5px ${it.bundle?.number_outline}` }}>19</span>
                            : <svg viewBox="-24 -24 48 48"><ArtShape a={{ ...newArt(it.kind, "front", ident.colors, libraryPayload(it)), x: 0, y: 0, scale: it.kind === "text" ? 0.5 : 1 }} crest={crest} logo={logo} uid={`lib${i}`} /></svg>}
                        <span>{it.name}</span>
                      </button>
                    ))}
                  </div>
                </>
              ) : <p className="ds-hint">Save artwork, stripe groups or a number treatment to the franchise library from the selection panel, then reuse them on any uniform.</p>}
            </div>
          )}
          {leftTab === "layers" && (
            <ol className="js-layers">
              {layers.map((r) => (
                <li key={r.key} className={isSelRow(r.s) ? "is-on" : ""} onClick={() => setSel(r.s)}>
                  <span className="js-layers__thumb">
                    {r.bands ? <span className="ds-groupsw">{r.bands.map((b, j) => <i key={j} style={{ background: b.color, height: Math.max(2, Math.min(9, b.width / 3)) }} />)}</span>
                      : r.art ? <svg viewBox="-24 -24 48 48"><ArtShape a={{ ...r.art, x: 0, y: 0, scale: r.art.kind === "text" ? 0.4 : r.art.kind === "panel" ? 0.25 : 1, rotation: 0 }} crest={crest} logo={logo} uid={`ly${r.key}`} base={u.body} library={library} /></svg>
                        : <i style={{ background: r.key === "yoke" ? u.shoulder : r.key === "body" ? u.body : u.number_color }} />}
                  </span>
                  <span className="js-layers__name">{r.name}</span>
                  {r.art || r.group ? (
                    <span className="js-layers__btns">
                      <button type="button" title={r.locked ? "Unlock" : "Lock"} onClick={(e) => { e.stopPropagation(); if (r.art) setArt(r.art.id, { locked: !r.locked }); else setGroup(r.group.id, (g) => ({ ...g, locked: !r.locked })); }}>{r.locked ? "🔒" : "🔓"}</button>
                      <button type="button" title={r.hidden ? "Show" : "Hide"} onClick={(e) => { e.stopPropagation(); if (r.art) setArt(r.art.id, { hidden: !r.hidden }); else setGroup(r.group.id, (g) => ({ ...g, hidden: !r.hidden })); }}>{r.hidden ? "◌" : "●"}</button>
                    </span>
                  ) : null}
                </li>
              ))}
            </ol>
          )}
          {leftTab === "jersey" && (
            <div className="js-settings">
              {sec("Templates", (
                <>
                  <div className="ds-kits">
                    {KIT_TEMPLATES.map(([k, label, fn]) => (
                      <button key={k} type="button" disabled={!canEdit} onClick={() => editU((uu) => Object.assign(uu, fn({ ...uu }, ident.colors)))}>
                        <JerseyFlat u={fn({ ...u }, ident.colors)} side="front" crest={crest} logo={logo} preview={preview} uid={`kit-${k}`} library={library} />
                        <span>{label}</span>
                      </button>
                    ))}
                  </div>
                  <button type="button" className="ds-unveil ds-surprise" disabled={!canEdit} onClick={() => editU((uu) => {
                    const rnd = (a) => a[Math.floor(Math.random() * a.length)];
                    const c = ident.colors;
                    Object.assign(uu, rnd(KIT_TEMPLATES)[2]({ ...uu }, c));
                    Object.assign(uu, { pattern: rnd(PATTERNS), pattern_color: rnd([c.secondary, c.accent, c.neutral]), number_style: rnd(["solid", "double", "drop", "split", "felt"]),
                      texture: rnd(["knit", "mesh", "satin", "sublimated"]), stripe: rnd(["single", "double", "triple", "heritage", "split"]), chest_band: Math.random() < 0.3,
                      yoke_shape: rnd(["square", "rounded", "pointed"]), elbow_stripes: Math.random() < 0.4 });
                  })}>Surprise me</button>
                </>
              ), true)}
              {sec("Cut & trim", (
                <>
                  <span className="ds-label">Preset stripes</span>
                  <Chips value={u.stripe} options={options?.stripes || ["none", "single", "double", "triple", "heritage", "split"]} onPick={(v) => setU("stripe", v)} />
                  <span className="ds-label">Collar</span>
                  <Chips value={u.collar} options={options?.collars || ["v-neck", "lace", "crew", "laced-v", "bib", "wishbone", "mock"]} onPick={(v) => setU("collar", v)} />
                  {u.collar === "wishbone" ? <><span className="ds-label">Collar insert</span>{swatches(u.collar_insert || u.stripe_accent, (c) => setU("collar_insert", c))}</> : null}
                  <span className="ds-label">Cut</span>
                  <Chips value={u.cut || "player"} options={["player", "goalie"]} labels={{ goalie: "goalie (roomier body and arms)" }} onPick={(v) => setU("cut", v)} />
                  {check("Fight strap", u.fight_strap, (v) => setU("fight_strap", v))}
                  {u.fight_strap ? swatches(u.fight_strap_color || u.collar_color, (c) => setU("fight_strap_color", c)) : null}
                  <span className="ds-label">Number font</span>
                  <Chips value={u.number_font} options={options?.number_fonts || ["block", "athletic", "serif", "rounded", "condensed"]} onPick={(v) => setU("number_font", v)} />
                  <label className="ds-row"><span>Chest text</span><input maxLength={14} placeholder="crest instead" value={u.front_text || ""} onChange={(e) => setU("front_text", e.target.value.toUpperCase())} /></label>
                  {check("Waist stripes (presets)", u.waist_stripe, (v) => setU("waist_stripe", v))}
                  {check("Laces", u.laces, (v) => setU("laces", v))}
                  {check("Captain letter", u.captain_letter, (v) => setU("captain_letter", v))}
                  {check("Vintage wash", u.vintage, (v) => setU("vintage", v))}
                  {u.vintage ? <Chips value={u.vintage_scope || "all"} options={["all", "stripes", "crest"]} labels={{ all: "Whole sweater", stripes: "Stripes only", crest: "Crest only" }} onPick={(v) => setU("vintage_scope", v)} /> : null}
                  {!["home", "away"].includes(slot) ? <button type="button" className="ds-tool ds-tool--warn" onClick={() => edit((d) => { d.uniforms[slot] = null; })}>Remove {SLOT_META[slot].label}</button> : null}
                </>
              ))}
              {sec("Pattern", (
                <>
                  <Chips value={u.pattern || "none"} options={options?.patterns || PATTERNS} onPick={(v) => setU("pattern", v)} />
                  {(u.pattern || "none") !== "none" ? (
                    <>
                      {swatches(u.pattern_color || u.stripe_accent, (c) => setU("pattern_color", c))}
                      <span className="ds-label">Mask: where it shows</span>
                      <Chips value={u.pattern_zone || "body"} options={options?.pattern_zones || ["body", "upper", "lower", "hem", "sleeves", "all"]} onPick={(v) => setU("pattern_zone", v)} />
                      {slider("Scale", u.pattern_scale ?? 1, 0.4, 2.5, 0.05, (v) => setU("pattern_scale", v))}
                      {slider("Turn", u.pattern_rotation ?? 0, -90, 90, 1, (v) => setU("pattern_rotation", v))}
                      {slider("Strength", u.pattern_opacity ?? 1, 0.1, 1, 0.05, (v) => setU("pattern_opacity", v))}
                      {slider("Slide across", u.pattern_offset_x ?? 0, -0.5, 0.5, 0.01, (v) => setU("pattern_offset_x", v))}
                      {slider("Slide up/down", u.pattern_offset_y ?? 0, -0.5, 0.5, 0.01, (v) => setU("pattern_offset_y", v))}
                      {["checker", "camo"].includes(u.pattern) ? <><span className="ds-label">Second colour</span>{swatches(u.pattern_color2 || "none", (c) => setU("pattern_color2", c === "none" ? "" : c), "none")}</> : null}
                      <button type="button" className="ds-tool" onClick={() => editU((uu) => { uu.pattern_rotation = 0; uu.pattern_opacity = 1; uu.pattern_offset_x = 0; uu.pattern_offset_y = 0; uu.pattern_scale = 1; })}>Reset placement</button>
                      {u.pattern === "gradient" ? <Chips value={u.gradient_dir || "down"} options={["down", "up", "across", "diagonal"]} onPick={(v) => setU("gradient_dir", v)} /> : null}
                      {u.pattern === "stars" ? <p className="ds-hint">Click any star on the jersey to detach it and move it on its own.</p> : null}
                      {(u.pattern_skip || []).length ? <button type="button" className="ds-tool" onClick={() => setU("pattern_skip", [])}>Restore detached stars</button> : null}
                    </>
                  ) : null}
                </>
              ))}
              {sec("Fabric & details", (
                <>
                  <span className="ds-label">Body fabric</span>
                  <Chips value={u.texture || "knit"} options={options?.textures || ["knit", "mesh", "satin", "sublimated"]} onPick={(v) => setU("texture", v)} />
                  {shine}
                  <span className="ds-label">Sleeve fabric</span>
                  <Chips value={u.sleeve_texture || ""} options={["", ...(options?.textures || ["knit", "mesh", "satin", "sublimated"])]} labels={{ "": "same" }} onPick={(v) => setU("sleeve_texture", v)} />
                  {check("Chest band", u.chest_band, (v) => setU("chest_band", v))}
                  {u.chest_band ? swatches(u.chest_band_color || u.stripe_color, (c) => setU("chest_band_color", c)) : null}
                  {check("Elbow stripes", u.elbow_stripes, (v) => setU("elbow_stripes", v))}
                  {check("Yoke onto the sleeves", u.yoke_sleeves, (v) => setU("yoke_sleeves", v))}
                  <span className="ds-label">Hidden inscription (inside the collar)</span>
                  <input className="js-input" maxLength={24} placeholder="EST. 1992 · FOR THE CITY" value={u.collar_inscription || ""} onChange={(e) => setU("collar_inscription", e.target.value.replace(/[^A-Za-z0-9 .&'#\u2022-]/g, ""))} />
                </>
              ))}
              {sec("Named colours", (
                <>
                  <Chips value={scope} options={["jersey", "all"]} labels={{ jersey: "Change on this jersey", all: "Change on every linked jersey" }} onPick={setScope} />
                  <ol className="js-named">
                    {named.map((n, i) => {
                      const use = colorUsage(u, n.hex);
                      return (
                        <li key={i}>
                          <label className="js-named__sw" style={{ background: n.hex }}><input type="color" value={n.hex} onChange={(e) => recolorNamed(i, e.target.value)} /></label>
                          <input value={n.name} maxLength={20} onChange={(e) => edit((d) => { d.named_colors = named.map((x, j) => (j === i ? { ...x, name: e.target.value.replace(/[^A-Za-z0-9 .&'-]/g, "") } : x)); })} />
                          <button type="button" className="ds-mini" onClick={() => setColorPick(colorPick === i ? null : i)}>{use.length}</button>
                          {colorPick === i ? <small className="js-named__use">{use.length ? use.join(" · ") : "Not used on this jersey"}</small> : null}
                        </li>
                      );
                    })}
                  </ol>
                  <div className="ds-btnrow">
                    <button type="button" className="ds-tool" disabled={named.length >= 12} onClick={() => edit((d) => { d.named_colors = [...named, { name: "New colour", hex: "#C9A227" }]; })}>+ Name a colour</button>
                  </div>
                  {check("Keep this jersey's colours independent", u.independent_colors, (v) => setU("independent_colors", v))}
                  <p className="ds-hint">Change a named colour and every piece using it follows. "Every linked jersey" skips jerseys marked independent (a heritage set keeping its antique gold).</p>
                </>
              ))}
              {sec("Variants", (
                <>
                  <span className="ds-label">Palette swap preview</span>
                  <div className="js-perms">
                    {perms.map(([label, mm, pu]) => (
                      <button key={label} type="button" disabled={!canEdit} onClick={() => editU((uu) => mapColors(uu, (v) => mm[v] || v))}>
                        <JerseyFlat u={pu} side="front" crest={crest} logo={logo} preview={preview} uid={`pm-${label}`} library={library} />
                        <span>{label}</span>
                      </button>
                    ))}
                  </div>
                  <span className="ds-label">Copy this jersey to</span>
                  <div className="ds-btnrow">
                    {SLOTS.filter((k) => k !== slot).map((k) => <button key={k} type="button" className="ds-tool" disabled={!canEdit} onClick={() => edit((d) => { d.uniforms[k] = clone(d.uniforms[slot]); })}>{SLOT_META[k].label}{ident.uniforms?.[k] ? " ↺" : ""}</button>)}
                  </div>
                  <span className="ds-label">Swap two colours on this jersey</span>
                  <div className="ds-swapper">
                    {usedColors.map((c) => <button key={c} type="button" style={{ background: c }} title={nameOf(c) || c} className={swapA === c ? "is-on" : ""} aria-label={c} onClick={() => { if (!swapA) { setSwapA(c); return; } if (swapA !== c) swapColors(swapA, c); setSwapA(null); }} />)}
                  </div>
                  {versions.length > 1 ? (
                    <>
                      <span className="ds-label">Era archive: bring back an old sweater</span>
                      <select className="js-input" value={restoreV} onChange={(e) => setRestoreV(e.target.value)}>
                        <option value="">Pick an identity version…</option>
                        {versions.map((v) => <option key={v.version} value={v.version}>v{v.version} · {v.identity?.name}{v.effective_season ? ` · ${v.effective_season}` : ""}</option>)}
                      </select>
                      {vSel ? (
                        <div className="ds-btnrow">
                          {SLOTS.filter((k) => vSel.identity?.uniforms?.[k]).map((k) => <button key={k} type="button" className="ds-tool" disabled={!canEdit} onClick={() => edit((d) => { d.uniforms[slot] = clone(vSel.identity.uniforms[k]); })}>Use its {SLOT_META[k].label}</button>)}
                        </div>
                      ) : null}
                    </>
                  ) : null}
                </>
              ))}
              {sec("Preview player", (
                <>
                  <label className="ds-row"><span>Name</span><input maxLength={16} value={preview.name} onChange={(e) => setPreview({ ...preview, name: e.target.value })} /></label>
                  <label className="ds-row"><span>Number</span><input type="number" min={0} max={99} value={preview.number} onChange={(e) => setPreview({ ...preview, number: Math.max(0, Math.min(99, Number(e.target.value) || 0)) })} /></label>
                  <label className="ds-row"><span>Letter</span><select value={preview.letter} onChange={(e) => setPreview({ ...preview, letter: e.target.value })}><option value="C">C</option><option value="A">A</option><option value="">none</option></select></label>
                  <div className="ds-btnrow">{["11", "44", "88", "19"].map((n) => <button key={n} type="button" className="ds-tool" onClick={() => setPreview({ ...preview, number: Number(n) })}>#{n}</button>)}</div>
                </>
              ))}
              {hits ? sec("What sells", <ul className="ds-tips">{CREATIVE_TIPS.map(([k, label]) => <li key={k} className={hits.has(k) ? "is-done" : ""}>{label}</li>)}</ul>) : null}
            </div>
          )}
        </aside>

        <div className="js-canvas">
          <div className="js-ctools">
            <div className="ds-btnrow">
              <button type="button" className={`ds-tool ${tool === "select" ? "is-on" : ""}`} onClick={() => { setTool("select"); setDraft(null); }}>Select</button>
              <button type="button" className={`ds-tool ${tool === "panel" ? "is-on" : ""}`} disabled={!canEdit} onClick={() => { setTool("panel"); setDraft(null); }}>Draw panel</button>
              <button type="button" className="ds-tool" disabled={!selArt && !selGroup} onClick={mirrorSel}>Mirror</button>
              <button type="button" className="ds-tool" disabled={!selArt && sel.t !== "crest" && sel.t !== "letter"} onClick={centreSel}>Centre</button>
            </div>
            {tool === "panel" ? (
              <div className="js-drawbar">
                <span>Click points on the front or back. {draft ? `${draft.pts.length} point${draft.pts.length === 1 ? "" : "s"}` : ""}</span>
                <button type="button" className="ds-tool" disabled={!draft || draft.pts.length < 3} onClick={finishPanel}>Finish (Enter)</button>
                <button type="button" className="ds-tool" onClick={() => { setDraft(null); setTool("select"); }}>Cancel</button>
              </div>
            ) : null}
            <div className="ds-btnrow">
              <button type="button" className="ds-tool" onClick={() => zoomStep(-0.6)} disabled={zoom.z <= 1}>−</button>
              <button type="button" className="ds-tool" onClick={() => setZoom({ z: 1, x: 0, y: 0 })}>Fit jersey</button>
              <button type="button" className="ds-tool" onClick={() => zoomStep(0.6)}>+</button>
              <button type="button" className={`ds-tool ${worn ? "is-on" : ""}`} onClick={() => setWorn(!worn)}>Worn view</button>
              <button type="button" className={`ds-tool ${showHidden ? "is-on" : ""}`} onClick={() => setShowHidden(!showHidden)}>Hidden details</button>
            </div>
            <div className="js-backdrops" role="group" aria-label="Backdrop">
              <span>Backdrop</span>
              {BACKDROPS.map(([k, label]) => <button key={k} type="button" className={backdrop === k ? "is-on" : ""} aria-pressed={backdrop === k} onClick={() => setBackdrop(k)}><i style={backdropFor(k, u, ident.colors).style} />{label}</button>)}
            </div>
          </div>
          {hard.length ? (
            <div className="js-read" role="status">
              <span><b>{hard.map((p) => p.label).join(" and ")} {hard.length > 1 || hard[0].key === "number_color" ? "are" : "is"} hard to read</b> on this jersey.{hard.some((p) => p.blocks) ? " It can't be applied until the numbers stand out." : ""}</span>
              <button type="button" className="ds-tool" disabled={!canEdit} onClick={() => editU((uu) => Object.assign(uu, fixReadability(uu, ident.colors)))}>Fix it</button>
            </div>
          ) : null}
          <div className={`js-stage is-${stage.light ? "light" : "dark"}`} style={stage.style} ref={stageRef}>
            {!is3D ? (
              <div className="js-zoom" ref={zoomRef} style={{ transform: `translate(${zoom.x}px, ${zoom.y}px) scale(${zoom.z})` }} onDoubleClick={tool === "select" ? onDouble : undefined}>
                {["front", "back"].map((sd) => (
                  <figure key={sd}>
                    <JerseyFlat u={u} side={sd} crest={crest} logo={logo} preview={preview} active={sel.idle ? null : field} uid="main" library={library}
                      editable={canEdit} sel={sel} onSelect={setSel} onPatch={(mut) => editU(mut)}
                      worn={worn} showHidden={showHidden} tool={tool} drawPts={draft && draft.side === sd ? draft.pts : null} onDrawClick={onDrawClick} />
                    <figcaption>{sd === "front" ? "Front" : "Back"}</figcaption>
                  </figure>
                ))}
              </div>
            ) : (
              <div className="ds-3d">
                <div className="ds-3d__views">
                  {["front", "side", "back"].map((v) => <button key={v} type="button" className={`ds-tool ${view3d === v ? "is-on" : ""}`} onClick={() => setView3d(v)}>{v[0].toUpperCase() + v.slice(1)}</button>)}
                  <button type="button" className={`ds-tool ${place3d && selArt ? "is-on" : ""}`} disabled={!selArt || selArt.locked || !canEdit}
                    title={selArt ? "Press on the jersey to drop the picked artwork there, drag to slide it" : "Pick a piece of artwork first"}
                    onClick={() => setPlace3d(!place3d)}>{place3d && selArt ? "Placing on 3D…" : "Place art on 3D"}</button>
                </div>
                <Suspense fallback={<div className="ds-loading">Stitching…</div>}>
                  <UniformStudio3D uniform={u} crest={crest} crestFallbackSrc={crest ? null : logo} preview={preview} view={view3d} height="100%"
                    onPickRegion={(k) => k && setSel({ t: "zone", k })} activeRegion={field} autoRotate={spin} pixel={pixel} library={library}
                    placeArt={place3d && selArt && !selArt.locked && canEdit ? selArt : null}
                    onPlaceArt={(sd, x, y) => selArt && setArt(selArt.id, { side: sd, x, y })} />
                </Suspense>
                <div className="ds-3d__pick">{place3d && selArt ? <>Placing: <b>{selArt.kind === "text" ? selArt.text : selArt.kind}</b> · press and drag on the jersey (orbit is paused; use the view buttons)</> : <>Painting: <b>{REGION_LABEL[field] || field || inspectTitle}</b></>}</div>
              </div>
            )}
          </div>
        </div>

        <aside className="js-right">
          <h4 className="js-right__title">{inspectTitle}</h4>
          {sel.t === "zone" && (
            <>
              <div className="ds-fields">
                {ZONES.filter(([k]) => (k !== "sleeve2" || u.sleeve_link === false) && (k !== "back_body" || u.back_body)).map(([k, label]) => (
                  <button key={k} type="button" className={`ds-field ${field === k ? "is-on" : ""}`} onClick={() => setField(k)} title={label}>
                    <span style={{ background: zoneValue(k) || "transparent" }} />{label}
                  </button>
                ))}
              </div>
              {swatches(zoneValue(field), (c) => setU(field, c), ["cuff_color", "hem_color", "elbow_patch_color"].includes(field) ? "empty" : null)}
              {nameOf(zoneValue(field)) ? <p className="ds-hint">Named colour: <b>{nameOf(zoneValue(field))}</b></p> : null}
              {field === "body" && (
                <>
                  {check("Give the back its own colour", !!u.back_body, (v) => setU("back_body", v ? (u.shoulder || u.body) : ""))}
                  <span className="ds-label">Fabric</span>
                  <Chips value={u.texture || "knit"} options={options?.textures || ["knit", "mesh", "satin", "sublimated"]} onPick={(v) => setU("texture", v)} />
                  {shine}
                </>
              )}
              {field === "shoulder" && (
                <>
                  <span className="ds-label">Yoke shape (drag the handle to set its depth)</span>
                  <Chips value={u.yoke_shape || "square"} options={["square", "rounded", "pointed", "full", "raglan"]} onPick={(v) => setU("yoke_shape", v)} />
                  {slider("Depth", u.yoke_depth ?? 92, 60, 170, 1, (v) => setU("yoke_depth", v))}
                  {check("Piping along the yoke and sides", u.piping, (v) => setU("piping", v))}
                  {u.piping ? <>{swatches(u.piping_color || u.stripe_accent, (c) => setU("piping_color", c))}{slider("Piping width", u.piping_width ?? 2, 1, 6, 0.5, (v) => setU("piping_width", v))}</> : null}
                </>
              )}
              {(field === "sleeve" || field === "sleeve2") && (
                <>
                  {check("Link both sleeves (untick for an asymmetric look)", u.sleeve_link !== false, (v) => editU((uu) => { uu.sleeve_link = v; if (!v && !uu.sleeve2) uu.sleeve2 = uu.sleeve; }))}
                  <span className="ds-label">Sleeve fabric</span>
                  <Chips value={u.sleeve_texture || ""} options={["", ...(options?.textures || ["knit", "mesh", "satin", "sublimated"])]} labels={{ "": "same" }} onPick={(v) => setU("sleeve_texture", v)} />
                </>
              )}
              {field === "cuff_color" && <Chips value={u.cuff_style || "wide"} options={["wide", "narrow", "split"]} onPick={(v) => setU("cuff_style", v)} />}
              {field === "elbow_patch_color" && <Chips value={u.elbow_patch || "none"} options={["none", "oval", "diamond", "wrap"]} onPick={(v) => setU("elbow_patch", v)} />}
              {field === "hem_color" && <Chips value={u.hem_shape || "straight"} options={["straight", "curved", "droptail"]} labels={{ droptail: "drop-tail" }} onPick={(v) => setU("hem_shape", v)} />}
              {field === "side_panel_color" && check("Side panels on", u.side_panels, (v) => setU("side_panels", v))}
              {(field === "stripe_color" || field === "stripe_accent") && (
                <>
                  <Chips value={u.stripe} options={options?.stripes || ["none", "single", "double", "triple", "heritage", "split"]} onPick={(v) => setU("stripe", v)} />
                  <button type="button" className="ds-tool" disabled={!canEdit} onClick={convertStripes}>Rebuild these as custom stripes</button>
                </>
              )}
              <p className="ds-hint">Click any part of the jersey: body, yoke, sleeves, cuffs, elbows, side panels, hem, collar, numbers, nameplate, a stripe, a star or any artwork.</p>
            </>
          )}
          {sel.t === "crest" && (
            <>
              <span className="ds-label">Chest mark</span>
              <select className="js-input" value={String(u.chest_mark ?? -1)} onChange={(e) => setU("chest_mark", Number(e.target.value))}>
                <option value="-1">Primary crest</option>
                {library.map((it, i) => (it.kind === "pixel" || it.kind === "icon" || it.kind === "text" ? <option key={i} value={i}>{it.name}</option> : null))}
              </select>
              {slider("Size", u.crest_scale ?? 1, 0.5, 1.5, 0.05, (v) => setU("crest_scale", v))}
              {slider("Left / right", u.crest_x ?? 0, -0.8, 0.8, 0.01, (v) => setU("crest_x", v))}
              {slider("Up / down", u.crest_y ?? 0, -0.6, 0.9, 0.01, (v) => setU("crest_y", v))}
              <span className="ds-label">Outline</span>
              {swatches(u.crest_outline_color, (c) => setU("crest_outline_color", c), "empty")}
              {u.crest_outline_color ? slider("Outline width", u.crest_outline_width ?? 2, 0, 8, 0.5, (v) => setU("crest_outline_width", v)) : null}
              <span className="ds-label">Application</span>
              <Chips value={u.crest_finish || "printed"} options={["printed", "twill", "felt", "embroidered"]} labels={{ twill: "layered twill" }} onPick={(v) => setU("crest_finish", v)} />
              <div className="ds-btnrow">
                <button type="button" className="ds-tool" onClick={() => editU((uu) => Object.assign(uu, { crest_x: 0, crest_y: 0, crest_scale: 1 }))}>Reset</button>
                <button type="button" className="ds-tool" onClick={() => setU("crest_hidden", !u.crest_hidden)}>{u.crest_hidden ? "Show crest" : "Hide crest"}</button>
              </div>
              <p className="ds-hint">Drag it on the front. Snap points: centre, upper chest, captain spot.</p>
            </>
          )}
          {sel.t === "letter" && (
            <>
              {check("Show the captain letter", u.captain_letter, (v) => setU("captain_letter", v))}
              <span className="ds-label">Preview</span>
              <Chips value={preview.letter} options={["C", "A", ""]} labels={{ "": "none" }} onPick={(v) => setPreview({ ...preview, letter: v })} />
              <span className="ds-label">Outline</span>
              {swatches(u.letter_outline || u.number_outline, (c) => setU("letter_outline", c))}
              <div className="ds-btnrow">
                <button type="button" className="ds-tool" onClick={() => editU((uu) => { uu.letter_x = 262; uu.letter_y = 124; })}>Right chest</button>
                <button type="button" className="ds-tool" onClick={() => editU((uu) => { uu.letter_x = 138; uu.letter_y = 124; })}>Left chest</button>
              </div>
              {crestDist < 60 * Number(u.crest_scale || 1) + 16 && !u.crest_hidden ? <p className="ds-warnline">The letter overlaps the crest. Drag it clear.</p> : null}
              <p className="ds-hint">Drag the letter on the front view.</p>
            </>
          )}
          {sel.t === "number" && (
            <>
              <span className="ds-label">Style</span>
              <Chips value={u.number_style || "solid"} options={options?.number_styles || ["solid", "double", "drop", "split", "felt", "hollow"]} onPick={(v) => setU("number_style", v)} />
              <span className="ds-label">Fill</span>
              {swatches(u.number_color, (c) => setU("number_color", c))}
              <span className="ds-label">Inner stroke</span>
              {swatches(u.number_outline, (c) => setU("number_outline", c))}
              <span className="ds-label">Outer stroke</span>
              {swatches(u.number_outer_color, (c) => setU("number_outer_color", c), "empty")}
              <span className="ds-label">Shadow</span>
              {swatches(u.number_shadow_color, (c) => setU("number_shadow_color", c), "empty")}
              <span className="ds-label">Stitching</span>
              {swatches(u.number_stitch, (c) => setU("number_stitch", c), "empty")}
              <Chips value={u.number_finish || "matte"} options={["matte", "metallic"]} onPick={(v) => setU("number_finish", v)} />
              {slider("Back size", u.number_scale ?? 1, 0.5, 1.4, 0.05, (v) => setU("number_scale", v))}
              {slider("Back height", u.number_y ?? 0, -60, 60, 1, (v) => setU("number_y", v))}
              {check("Small front number", u.front_number, (v) => setU("front_number", v))}
              {u.front_number ? slider("Front number size", u.front_number_size ?? 38, 20, 80, 1, (v) => setU("front_number_size", v)) : null}
              <div className="ds-btnrow">
                <button type="button" className="ds-tool" onClick={() => saveToLibrary({ name: `Numbers ${library.length + 1}`, kind: "numbers", bundle: Object.fromEntries(["number_style", "number_font", "number_color", "number_outline", "number_outer_color", "number_shadow_color", "number_stitch", "number_finish"].map((k) => [k, u[k] ?? ""])) })}>Save treatment to library</button>
              </div>
              <p className="ds-hint">Try #11, #44 and #88 under Jersey › Preview player to check the hard pairs.</p>
            </>
          )}
          {sel.t === "name" && (
            <>
              {swatches(u.name_color, (c) => setU("name_color", c))}
              <Chips value={u.nameplate} options={options?.nameplates || ["arched", "straight", "vertical-arch"]} onPick={(v) => setU("nameplate", v)} />
              {slider("Letter size", u.name_size ?? 22, 12, 36, 1, (v) => setU("name_size", v))}
              {slider("Letter spacing", u.name_spacing ?? 2, 0, 10, 0.5, (v) => setU("name_spacing", v))}
              {u.nameplate !== "straight" ? slider("Curve", u.name_arc ?? 1, 0, 1.6, 0.05, (v) => setU("name_arc", v)) : null}
              {slider("Height", u.name_y ?? 0, -30, 40, 1, (v) => setU("name_y", v))}
              <div className="ds-btnrow">
                <button type="button" className="ds-tool" onClick={() => setPreview({ ...preview, name: "Vanderschooten" })}>Long surname</button>
                <button type="button" className="ds-tool" onClick={() => setPreview({ ...preview, name: "Fox" })}>Short surname</button>
              </div>
            </>
          )}
          {sel.t === "snum" && (
            <>
              {check("Sleeve numbers", u.sleeve_numbers !== false, (v) => setU("sleeve_numbers", v))}
              {slider("Size", u.sleeve_number_scale ?? 1, 0.5, 1.6, 0.05, (v) => setU("sleeve_number_scale", v))}
              {slider("Position on the arm", u.sleeve_number_y ?? 0, -30, 30, 1, (v) => setU("sleeve_number_y", v))}
            </>
          )}
          {sel.t === "patch" && (
            <>
              <Chips value={u.shoulder_patch || "none"} options={options?.shoulder_patches || PATCHES} onPick={(v) => setU("shoulder_patch", v)} />
              {(u.shoulder_patch || "none") === "pixel" ? <PixelPatch u={u} disabled={!canEdit} onChange={(v) => setU("patch_pixels", v)} /> : null}
              {(u.shoulder_patch || "none") === "icon" ? <IconPicker compact onPick={(ic) => setU("patch_icon", ic)} /> : null}
              {(u.shoulder_patch || "none") === "anniversary" ? <label className="ds-row"><span>Patch text</span><input maxLength={6} value={u.patch_text || ""} placeholder="25" onChange={(e) => setU("patch_text", e.target.value.replace(/[^A-Za-z0-9 .'#-]/g, ""))} /></label> : null}
              <p className="ds-hint">Want a different patch on each shoulder? Add artwork to the right sleeve and the left sleeve instead.</p>
            </>
          )}
          {sel.t === "motif" && (
            <>
              <p className="ds-hint">This star is part of the Stars pattern.</p>
              <div className="ds-btnrow">
                <button type="button" className="ds-tool" disabled={!canEdit} onClick={() => {
                  const i = sel.i;
                  const [x, y] = STAR_SPOTS[i] || [200, 200];
                  const s = Number(u.pattern_scale || 1);
                  const a = { ...newArt("star", "front", ident.colors), id: newId("m"), x: Math.round(200 + (x - 200) * s), y: Math.round(220 + (y - 220) * s), scale: 0.5 * s, fill: u.pattern_color || u.stripe_accent };
                  editU((uu) => { uu.pattern_skip = [...new Set([...(uu.pattern_skip || []), i])]; uu.art = [...(uu.art || []), a].slice(-24); });
                  setSel({ t: "art", id: a.id });
                }}>Detach this star</button>
                <button type="button" className="ds-tool" onClick={() => { setLeftTab("jersey"); setField("body"); }}>Edit pattern</button>
              </div>
              <p className="ds-hint">A detached star becomes its own piece: move it onto a cuff, resize it or recolour it.</p>
            </>
          )}
          {sel.t === "stripe" && selGroup && (
            <>
              <span className="ds-label">How it crosses the seams</span>
              <Chips value={selGroup.zone} options={STRIPE_ZONES.map(([k]) => k)} labels={Object.fromEntries(STRIPE_ZONES)} onPick={(v) => setGroup(selGroup.id, (g) => ({ ...g, zone: v }))} />
              {slider(selGroup.zone.startsWith("sleeve") || selGroup.zone === "sleeves" ? "Shoulder → cuff" : "Neck → hem", selGroup.pos ?? 0.8, 0, 1, 0.005, (v) => setGroup(selGroup.id, (g) => ({ ...g, pos: v })))}
              {slider("Angle", selGroup.angle ?? 0, -45, 45, 1, (v) => setGroup(selGroup.id, (g) => ({ ...g, angle: v })))}
              <span className="ds-label">Bands, top to bottom (drag the edge handles on the jersey)</span>
              <ol className="ds-bands">
                {(selGroup.bands || []).map((b, i) => (
                  <li key={i}>
                    <div className="ds-bands__head">
                      <span className="ds-bands__sw" style={{ background: b.color }} />
                      <b>{nameOf(b.color) || `Band ${i + 1}`}</b>
                      <button type="button" className="ds-mini" onClick={() => setGroup(selGroup.id, (g) => { g.bands.splice(i, 0, { ...b, width: Math.max(2, Math.round(b.width / 3)), gap: 0 }); return g; })} title="Add a border above">+↑</button>
                      <button type="button" className="ds-mini" onClick={() => setGroup(selGroup.id, (g) => { g.bands[i].gap = g.bands[i].gap || 0; g.bands.splice(i + 1, 0, { ...b, width: Math.max(2, Math.round(b.width / 3)), gap: 0 }); return g; })} title="Add a border below">+↓</button>
                      <button type="button" className="ds-mini is-warn" disabled={(selGroup.bands || []).length <= 1} onClick={() => setGroup(selGroup.id, (g) => { g.bands.splice(i, 1); return g; })}>×</button>
                    </div>
                    {swatches(b.color, (c) => setGroup(selGroup.id, (g) => { g.bands[i].color = c; return g; }))}
                    {slider("Width", b.width, 1, 60, 1, (v) => setGroup(selGroup.id, (g) => { g.bands[i].width = v; return g; }))}
                    {i < (selGroup.bands || []).length - 1 ? slider("Gap below", b.gap ?? 0, 0, 40, 1, (v) => setGroup(selGroup.id, (g) => { g.bands[i].gap = v; return g; })) : null}
                  </li>
                ))}
              </ol>
              <div className="ds-btnrow">
                <button type="button" className="ds-tool" disabled={(selGroup.bands || []).length >= 6} onClick={() => setGroup(selGroup.id, (g) => { if (g.bands.length) g.bands[g.bands.length - 1].gap = g.bands[g.bands.length - 1].gap || 4; g.bands.push({ color: u.stripe_accent, width: 6, gap: 0 }); return g; })}>+ Band</button>
                <button type="button" className="ds-tool" onClick={() => copyGroup(selGroup, selGroup.zone.startsWith("sleeve") || selGroup.zone === "sleeves" ? "body" : "sleeves")}>Copy to {selGroup.zone.startsWith("sleeve") || selGroup.zone === "sleeves" ? "body" : "sleeves"}</button>
                <button type="button" className="ds-tool" onClick={() => copyGroup(selGroup, selGroup.zone, 0.06)}>Duplicate</button>
                <button type="button" className="ds-tool" onClick={() => saveToLibrary({ name: `Stripes ${library.length + 1}`, kind: "stripes", group: { ...clone(selGroup), id: "lib" } })}>Save to library</button>
                <button type="button" className="ds-tool ds-tool--warn" onClick={() => { editU((uu) => { uu.stripe_groups = (uu.stripe_groups || []).filter((g) => g.id !== selGroup.id); }); setField("body"); }}>Delete</button>
              </div>
            </>
          )}
          {sel.t === "art" && selArt && (
            <>
              <Chips value={selArt.side} options={ART_SIDES.map(([k]) => k)} labels={SIDE_LABEL} onPick={(v) => setArt(selArt.id, { side: v, ...defaultSpot(v) })} />
              {selArt.kind === "text" && (
                <>
                  <label className="ds-row"><span>Text</span><input maxLength={24} value={selArt.text || ""} onChange={(e) => setArt(selArt.id, { text: e.target.value.toUpperCase().replace(/[^A-Z0-9 .&'#\u2022-]/g, "") })} /></label>
                  <Chips value={selArt.font || "block"} options={options?.number_fonts || ["block", "athletic", "serif", "rounded", "condensed"]} onPick={(v) => setArt(selArt.id, { font: v })} />
                  {slider("Letter size", selArt.size ?? 34, 8, 80, 1, (v) => setArt(selArt.id, { size: v }))}
                  {slider("Letter spacing", selArt.spacing ?? 0, -2, 20, 0.5, (v) => setArt(selArt.id, { spacing: v }))}
                  {slider("Bend (− smile / + arch)", selArt.curve ?? 0, -1, 1, 0.05, (v) => setArt(selArt.id, { curve: v }))}
                  <p className="ds-hint">On the jersey: drag the end dots to set the baseline and slope, the top dot to bend it.</p>
                </>
              )}
              {selArt.kind === "icon" && <IconPicker compact onPick={(ic) => setArt(selArt.id, { icon: ic })} />}
              {selArt.kind === "pixel" && (
                <PixelPatch u={{ ...u, patch_pixels: selArt.pixels, number_outline: selArt.stroke && selArt.stroke !== "none" ? selArt.stroke : "#071233", stripe_color: selArt.fill, stripe_accent: selArt.color3 || "#FFE23A", number_color: selArt.color4 || "#D3242C" }}
                  disabled={!canEdit} onChange={(v) => setArt(selArt.id, { pixels: v })} />
              )}
              {selArt.kind === "panel" && <p className="ds-hint">Drag the corner dots on the jersey to reshape the panel. It clips cleanly at the seams.</p>}
              <span className="ds-label">{selArt.kind === "pixel" ? "Ink 2" : "Fill"}</span>
              {swatches(selArt.fill, (c) => setArt(selArt.id, { fill: c }), "none")}
              <span className="ds-label">{selArt.kind === "pixel" ? "Ink 1" : "Outline"}</span>
              {swatches(selArt.stroke, (c) => setArt(selArt.id, { stroke: c }), "none")}
              {selArt.kind === "pixel" ? (
                <>
                  <span className="ds-label">Ink 3 · Ink 4</span>
                  {swatches(selArt.color3, (c) => setArt(selArt.id, { color3: c }))}
                  {swatches(selArt.color4, (c) => setArt(selArt.id, { color4: c }))}
                </>
              ) : slider("Outline width", selArt.stroke_width ?? 2, 0, 10, 0.5, (v) => setArt(selArt.id, { stroke_width: v }))}
              <span className="ds-label">What shows through</span>
              <Chips value={selArt.mode || "normal"} options={["normal", "cutout", "backing"]} labels={{ cutout: "cut out", backing: "with backing" }} onPick={(v) => setArt(selArt.id, { mode: v })} />
              {selArt.mode === "backing" ? (
                <>
                  {swatches(selArt.backing_color || "#F3E9D2", (c) => setArt(selArt.id, { backing_color: c }))}
                  <Chips value={selArt.backing_shape || "circle"} options={["circle", "rect"]} onPick={(v) => setArt(selArt.id, { backing_shape: v })} />
                  {slider("Padding", selArt.backing_pad ?? 6, 0, 24, 1, (v) => setArt(selArt.id, { backing_pad: v }))}
                </>
              ) : null}
              <Chips value={selArt.finish || "matte"} options={["matte", "metallic"]} onPick={(v) => setArt(selArt.id, { finish: v })} />
              {slider("Size", selArt.scale ?? 1, 0.2, 4, 0.05, (v) => setArt(selArt.id, { scale: v }))}
              {slider("Opacity", selArt.opacity ?? 1, 0.1, 1, 0.05, (v) => setArt(selArt.id, { opacity: v }))}
              {selArt.kind !== "panel" ? slider("Rotate", selArt.rotation ?? 0, -180, 180, 1, (v) => setArt(selArt.id, { rotation: v })) : null}
              {slider("X", selArt.x ?? 0, selArt.side.startsWith("sleeve") ? -90 : 40, selArt.side.startsWith("sleeve") ? 90 : 360, 1, (v) => setArt(selArt.id, { x: v }))}
              {slider("Y", selArt.y ?? 0, selArt.side.startsWith("sleeve") ? -180 : 10, selArt.side.startsWith("sleeve") ? 40 : 430, 1, (v) => setArt(selArt.id, { y: v }))}
              <div className="ds-btnrow">
                <button type="button" className="ds-tool" onClick={() => setArt(selArt.id, { flip: !selArt.flip })}>Flip</button>
                <button type="button" className="ds-tool" onClick={() => reorderArt(selArt.id, 1)}>Forward</button>
                <button type="button" className="ds-tool" onClick={() => reorderArt(selArt.id, -1)}>Behind</button>
                <button type="button" className="ds-tool" onClick={() => addArt({ ...clone(selArt), id: newId("a"), x: Number(selArt.x) + 14, y: Number(selArt.y) + 10 })}>Duplicate</button>
                <button type="button" className="ds-tool" onClick={() => setArt(selArt.id, { locked: !selArt.locked })}>{selArt.locked ? "Unlock" : "Lock"}</button>
                {["pixel", "icon", "text"].includes(selArt.kind) ? (
                  <button type="button" className="ds-tool" onClick={() => saveToLibrary({ name: selArt.kind === "text" ? String(selArt.text || "Lettering").slice(0, 24) : `${selArt.kind === "pixel" ? "Pixel badge" : String(selArt.icon?.icon || "Icon").split(":").pop()} ${library.length + 1}`, kind: selArt.kind, ...libraryPayload(selArt) })}>Save to library</button>
                ) : null}
                <button type="button" className="ds-tool ds-tool--warn" onClick={() => removeArt(selArt.id)}>Delete</button>
              </div>
              <p className="ds-hint">Arrow keys nudge (Shift for 10), Delete removes. Front and back pieces snap to the centre line and to the chest, captain, collar and hem spots.</p>
            </>
          )}
        </aside>
      </div>
    </div>
  );
}

// ------------------------------------------------------------------ 2D arena floor plan
function bowlPath(shape, x, y, w, h) {
  const r = shape === "barn" ? 10 : shape === "octagon" ? 0 : Math.min(w, h) * 0.42;
  if (shape === "octagon") {
    const c = Math.min(w, h) * 0.28;
    return `M${x + c},${y} L${x + w - c},${y} L${x + w},${y + c} L${x + w},${y + h - c} L${x + w - c},${y + h} L${x + c},${y + h} L${x},${y + h - c} L${x},${y + c} Z`;
  }
  return `M${x + r},${y} L${x + w - r},${y} Q${x + w},${y} ${x + w},${y + r} L${x + w},${y + h - r} Q${x + w},${y + h} ${x + w - r},${y + h} L${x + r},${y + h} Q${x},${y + h} ${x},${y + h - r} L${x},${y + r} Q${x},${y} ${x + r},${y} Z`;
}

function trimColor(arena, colors) {
  return colors?.[arena.boards_trim] || colors?.primary || "#1E3A8A";
}

export function ArenaPlan({ ident, arena, crest, logo, outdoor = false, uid = "a" }) {
  const colors = ident.colors;
  const W = 800;
  const H = 520;
  const rings = 5;
  const blue = "#1E4FD8";
  const rink = { x: 200, y: 175, w: 400, h: 170 };
  return (
    <svg className="ds-arena-plan" viewBox={`0 0 ${W} ${H}`} xmlns="http://www.w3.org/2000/svg">
      <rect width={W} height={H} fill={outdoor ? "#0E2B1C" : "#0b1430"} />
      {Array.from({ length: rings }).map((_, i) => {
        const pad = 30 + i * 28;
        const shape = outdoor ? "barn" : arena.shape;
        return (
          <path key={i} d={bowlPath(shape, pad, pad * 0.66, W - pad * 2, H - pad * 1.32)}
            fill={i % 2 ? arena.seat_color : shade(arena.seat_color, -0.18)} stroke="#071233" strokeWidth="3" />
        );
      })}
      {Array.from({ length: 16 }).map((_, i) => {
        const a = (i / 16) * Math.PI * 2;
        return <line key={i} x1={400 + Math.cos(a) * 230} y1={260 + Math.sin(a) * 150} x2={400 + Math.cos(a) * 420} y2={260 + Math.sin(a) * 280} stroke={arena.seat_accent} strokeWidth="5" opacity="0.8" />;
      })}
      {arena.shape === "horseshoe" && !outdoor ? <rect x="640" y="150" width="140" height="220" fill={arena.banner_color} stroke="#071233" strokeWidth="3" /> : null}
      {Array.from({ length: 8 }).map((_, i) => (
        <rect key={i} x={250 + i * 40} y="22" width="26" height="36" fill={arena.banner_color} stroke="#071233" strokeWidth="2" />
      ))}
      <path d={bowlPath("bowl", rink.x - 10, rink.y - 10, rink.w + 20, rink.h + 20)} fill="#071233" />
      <path d={bowlPath("bowl", rink.x, rink.y, rink.w, rink.h)} fill={arena.ice_tint} stroke={trimColor(arena, colors)} strokeWidth="7" />
      <line x1="400" y1={rink.y} x2="400" y2={rink.y + rink.h} stroke={arena.center_line} strokeWidth="6" />
      <line x1="345" y1={rink.y} x2="345" y2={rink.y + rink.h} stroke={blue} strokeWidth="6" />
      <line x1="455" y1={rink.y} x2="455" y2={rink.y + rink.h} stroke={blue} strokeWidth="6" />
      <line x1="226" y1={rink.y + 8} x2="226" y2={rink.y + rink.h - 8} stroke={arena.center_line} strokeWidth="2" />
      <line x1="574" y1={rink.y + 8} x2="574" y2={rink.y + rink.h - 8} stroke={arena.center_line} strokeWidth="2" />
      {[[262, 215], [262, 305], [538, 215], [538, 305]].map(([cx, cy], i) => <circle key={i} cx={cx} cy={cy} r="22" fill="none" stroke={arena.center_line} strokeWidth="2" />)}
      <circle cx="400" cy="260" r="34" fill="none" stroke={blue} strokeWidth="3" />
      {arena.ice_logo === "crest" ? <CrestInline crest={crest} logo={logo} x={400} y={260} size={62} id={`${uid}-ice`} /> : null}
      {arena.ice_logo === "wordmark" ? <text x="400" y="268" textAnchor="middle" fontFamily='"Luckiest Guy", sans-serif' fontSize="26" fill={colors.primary} stroke="#fff" strokeWidth="3" paintOrder="stroke fill">{ident.abbreviation}</text> : null}
      {arena.jumbotron && !outdoor ? <rect x="365" y="236" width="70" height="48" fill="none" stroke="#ffe23a" strokeWidth="2" strokeDasharray="6 4" /> : null}
      <rect x="250" y="476" width="300" height="30" rx="6" fill="#fff8ea" stroke="#071233" strokeWidth="3" />
      <text x="400" y="497" textAnchor="middle" fontFamily='"Luckiest Guy", sans-serif' fontSize="18" fill="#071233">{outdoor ? "OUTDOOR RINK" : String(arena.name || "").toUpperCase()}</text>
    </svg>
  );
}

function shade(hex, amt) {
  try {
    const c = new THREE.Color(hex);
    if (amt < 0) c.multiplyScalar(1 + amt);
    else c.lerp(new THREE.Color("#ffffff"), amt);
    return `#${c.getHexString()}`;
  } catch {
    return hex;
  }
}

// ------------------------------------------------------------------ textures
function useImage(src) {
  const [img, setImg] = useState(null);
  useEffect(() => {
    if (!src) {
      setImg(null);
      return undefined;
    }
    let alive = true;
    const im = new Image();
    im.crossOrigin = "anonymous";
    im.onload = () => alive && setImg(im);
    im.onerror = () => alive && setImg(null);
    im.src = src;
    return () => {
      alive = false;
    };
  }, [src]);
  return img;
}

function useCrestImg(crest, logo) {
  const url = useMemo(() => {
    if (!crest) return null;
    return URL.createObjectURL(new Blob([crestToSvgString(crest, 512)], { type: "image/svg+xml" }));
  }, [crest]);
  useEffect(() => () => url && URL.revokeObjectURL(url), [url]);
  return useImage(url || logo || null);
}

/** Serialises a mounted <svg> into an image (for the showcase jersey banner). */
function useSvgImage(svgEl, key) {
  const [img, setImg] = useState(null);
  useEffect(() => {
    if (!svgEl) return undefined;
    let alive = true;
    const xml = new XMLSerializer().serializeToString(svgEl);
    const url = URL.createObjectURL(new Blob([xml], { type: "image/svg+xml" }));
    const im = new Image();
    im.onload = () => alive && setImg(im);
    im.src = url;
    return () => {
      alive = false;
      URL.revokeObjectURL(url);
    };
  }, [svgEl, key]);
  return img;
}

function drawRink(ctx, w, h, arena, colors, crestImg, abbr, iceLogo) {
  ctx.fillStyle = arena.ice_tint || "#EAF6FF";
  ctx.fillRect(0, 0, w, h);
  const line = (x, color, lw) => {
    ctx.fillStyle = color;
    ctx.fillRect(x - lw / 2, 0, lw, h);
  };
  line(w / 2, arena.center_line, w * 0.012);
  line(w * 0.36, "#1E4FD8", w * 0.012);
  line(w * 0.64, "#1E4FD8", w * 0.012);
  line(w * 0.06, arena.center_line, w * 0.004);
  line(w * 0.94, arena.center_line, w * 0.004);
  ctx.strokeStyle = arena.center_line;
  ctx.lineWidth = w * 0.004;
  [[0.16, 0.27], [0.16, 0.73], [0.84, 0.27], [0.84, 0.73]].forEach(([x, y]) => {
    ctx.beginPath();
    ctx.arc(x * w, y * h, h * 0.15, 0, Math.PI * 2);
    ctx.stroke();
  });
  ctx.strokeStyle = "#1E4FD8";
  ctx.lineWidth = w * 0.005;
  ctx.beginPath();
  ctx.arc(w / 2, h / 2, h * 0.17, 0, Math.PI * 2);
  ctx.stroke();
  if (iceLogo === "crest" && crestImg) {
    const s = h * 0.32;
    ctx.drawImage(crestImg, w / 2 - s / 2, h / 2 - s / 2, s, s);
  } else if (iceLogo === "wordmark") {
    ctx.font = `900 ${h * 0.14}px "Luckiest Guy", sans-serif`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.lineWidth = h * 0.02;
    ctx.strokeStyle = "#fff";
    ctx.strokeText(abbr || "", w / 2, h / 2);
    ctx.fillStyle = colors.primary;
    ctx.fillText(abbr || "", w / 2, h / 2);
  }
  ctx.fillStyle = "rgba(255,255,255,0.18)";
  for (let i = 0; i < 60; i += 1) ctx.fillRect(Math.random() * w, Math.random() * h, w * 0.05, 1);
}

function useCanvasTexture(draw, deps, w = 1024, h = 440) {
  const tex = useMemo(() => {
    const cv = document.createElement("canvas");
    cv.width = w;
    cv.height = h;
    const t = new THREE.CanvasTexture(cv);
    t.colorSpace = THREE.SRGBColorSpace;
    t.anisotropy = 4;
    return t;
  }, [w, h]);
  const invalidate = useThree((s) => s.invalidate);
  useEffect(() => {
    const ctx = tex.image.getContext("2d");
    draw(ctx, w, h);
    tex.needsUpdate = true;
    invalidate();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);
  useEffect(() => () => tex.dispose(), [tex]);
  return tex;
}

// ------------------------------------------------------------------ 3D pieces
function roundedRectShape(w, h, r, chamfer = false) {
  const s = new THREE.Shape();
  const x = -w / 2;
  const y = -h / 2;
  if (chamfer) {
    s.moveTo(x + r, y);
    s.lineTo(x + w - r, y);
    s.lineTo(x + w, y + r);
    s.lineTo(x + w, y + h - r);
    s.lineTo(x + w - r, y + h);
    s.lineTo(x + r, y + h);
    s.lineTo(x, y + h - r);
    s.lineTo(x, y + r);
    s.closePath();
    return s;
  }
  s.moveTo(x + r, y);
  s.lineTo(x + w - r, y);
  s.quadraticCurveTo(x + w, y, x + w, y + r);
  s.lineTo(x + w, y + h - r);
  s.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  s.lineTo(x + r, y + h);
  s.quadraticCurveTo(x, y + h, x, y + h - r);
  s.lineTo(x, y + r);
  s.quadraticCurveTo(x, y, x + r, y);
  return s;
}

function ringGeometry(outerW, outerH, innerW, innerH, rOut, rIn, depth, chamfer) {
  const shape = roundedRectShape(outerW, outerH, rOut, chamfer);
  shape.holes.push(roundedRectShape(innerW, innerH, rIn, chamfer));
  const g = new THREE.ExtrudeGeometry(shape, { depth, bevelEnabled: false, curveSegments: 14 });
  g.rotateX(-Math.PI / 2);
  return g;
}

const RINK_W = 30;
const RINK_H = 12.8;

function Rink({ arena, colors, crestImg, abbr }) {
  const tex = useCanvasTexture((ctx, w, h) => drawRink(ctx, w, h, arena, colors, crestImg, abbr, arena.ice_logo),
    [arena.ice_tint, arena.center_line, arena.ice_logo, crestImg, abbr, colors.primary]);
  const iceGeo = useMemo(() => {
    const g = new THREE.ShapeGeometry(roundedRectShape(RINK_W, RINK_H, 4), 16);
    const pos = g.attributes.position;
    const uv = [];
    for (let i = 0; i < pos.count; i += 1) uv.push(pos.getX(i) / RINK_W + 0.5, pos.getY(i) / RINK_H + 0.5);
    g.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
    g.rotateX(-Math.PI / 2);
    return g;
  }, []);
  const boards = useMemo(() => ringGeometry(RINK_W + 0.5, RINK_H + 0.5, RINK_W, RINK_H, 4.2, 4, 0.55, false), []);
  const trim = useMemo(() => ringGeometry(RINK_W + 0.56, RINK_H + 0.56, RINK_W - 0.04, RINK_H - 0.04, 4.2, 4, 0.12, false), []);
  const glass = useMemo(() => ringGeometry(RINK_W + 0.36, RINK_H + 0.36, RINK_W + 0.3, RINK_H + 0.3, 4.15, 4.12, 1.1, false), []);
  return (
    <group>
      <mesh geometry={iceGeo} position={[0, 0.01, 0]}><meshStandardMaterial map={tex} roughness={0.25} metalness={0.05} /></mesh>
      <mesh geometry={boards}><meshStandardMaterial color="#f4f6fb" roughness={0.6} /></mesh>
      <mesh geometry={trim} position={[0, 0.5, 0]}><meshStandardMaterial color={trimColor(arena, colors)} roughness={0.5} /></mesh>
      <mesh geometry={glass} position={[0, 0.55, 0]}><meshStandardMaterial color="#cfe8ff" transparent opacity={0.16} roughness={0.05} /></mesh>
    </group>
  );
}

function SeatingBowl({ arena, outdoor }) {
  const rows = outdoor ? 16 : 13;
  const chamfer = !outdoor && arena.shape === "octagon";
  const geos = useMemo(() => {
    const out = [];
    for (let i = 0; i < rows; i += 1) {
      const gap = outdoor ? 7 : 1.6;
      const inW = RINK_W + gap + i * 1.25;
      const inH = RINK_H + gap + i * 1.25;
      const rIn = outdoor || arena.shape === "barn" ? 1.2 : chamfer ? 4 + i * 0.5 : 5 + i * 0.62;
      const rOut = outdoor || arena.shape === "barn" ? 1.2 : chamfer ? 4 + i * 0.5 + 0.4 : 5 + i * 0.62 + 0.62;
      out.push(ringGeometry(inW + 1.25, inH + 1.25, inW, inH, rOut, rIn, 0.62, chamfer));
    }
    return out;
  }, [rows, outdoor, arena.shape, chamfer]);
  useEffect(() => () => geos.forEach((g) => g.dispose()), [geos]);
  const accentEvery = 4;
  return (
    <group>
      {geos.map((g, i) => (
        <mesh key={i} geometry={g} position={[0, 0.6 + i * 0.62, 0]}>
          <meshStandardMaterial color={i % accentEvery === accentEvery - 1 ? arena.seat_accent : shade(arena.seat_color, i % 2 ? -0.12 : 0)} roughness={0.85} />
        </mesh>
      ))}
      {arena.shape === "horseshoe" && !outdoor ? (
        <mesh position={[RINK_W / 2 + 9, 5, 0]}><boxGeometry args={[2, 10, RINK_H + 14]} /><meshStandardMaterial color={arena.banner_color} /></mesh>
      ) : null}
    </group>
  );
}

function Banners({ arena, crestImg, count = 6, radius = 19, y = 9.6 }) {
  const tex = useCanvasTexture((ctx, w, h) => {
    ctx.fillStyle = arena.banner_color;
    ctx.fillRect(0, 0, w, h);
    ctx.fillStyle = "rgba(7,18,51,.85)";
    ctx.fillRect(0, h - 22, w, 22);
    if (crestImg) ctx.drawImage(crestImg, w * 0.15, h * 0.12, w * 0.7, w * 0.7);
  }, [arena.banner_color, crestImg], 128, 200);
  return (
    <group>
      {Array.from({ length: count }).map((_, i) => {
        const x = (i - (count - 1) / 2) * 3.2;
        return (
          <mesh key={i} position={[x, y, -radius * 0.55]}>
            <planeGeometry args={[2, 3.1]} />
            <meshStandardMaterial map={tex} side={THREE.DoubleSide} />
          </mesh>
        );
      })}
    </group>
  );
}

function Jumbotron({ arena, colors, crestImg }) {
  const tex = useCanvasTexture((ctx, w, h) => {
    ctx.fillStyle = "#050b22";
    ctx.fillRect(0, 0, w, h);
    if (crestImg) ctx.drawImage(crestImg, w / 2 - h * 0.38, h * 0.12, h * 0.76, h * 0.76);
    ctx.fillStyle = "rgba(255,255,255,.07)";
    for (let x = 0; x < w; x += 6) ctx.fillRect(x, 0, 1, h);
  }, [crestImg], 256, 160);
  const ref = useRef();
  useFrame((_, dt) => {
    if (ref.current) ref.current.rotation.y += dt * 0.25;
  });
  return (
    <group ref={ref} position={[0, 10.5, 0]}>
      <mesh><boxGeometry args={[4.6, 2.9, 4.6]} /><meshStandardMaterial color="#0b1430" /></mesh>
      {[0, 1, 2, 3].map((i) => (
        <mesh key={i} rotation={[0, (i * Math.PI) / 2, 0]} position={[Math.sin((i * Math.PI) / 2) * 2.31, 0, Math.cos((i * Math.PI) / 2) * 2.31]}>
          <planeGeometry args={[4.3, 2.6]} />
          <meshBasicMaterial map={tex} toneMapped={false} />
        </mesh>
      ))}
      <mesh position={[0, -1.6, 0]}><cylinderGeometry args={[2.6, 2.6, 0.3, 32]} /><meshBasicMaterial color={colors.accent || "#ffe23a"} toneMapped={false} /></mesh>
    </group>
  );
}

function Roof({ arena }) {
  if (arena.roof === "open") return null;
  if (arena.roof === "barn") {
    return (
      <group position={[0, 15, 0]}>
        {[-1, 1].map((s) => (
          <mesh key={s} position={[0, 2, s * 9]} rotation={[s * 0.42, 0, 0]}>
            <planeGeometry args={[56, 20]} />
            <meshStandardMaterial color="#2a1f1a" side={THREE.DoubleSide} />
          </mesh>
        ))}
      </group>
    );
  }
  if (arena.roof === "truss") {
    return (
      <group position={[0, 16.5, 0]}>
        {Array.from({ length: 9 }).map((_, i) => (
          <mesh key={i} position={[(i - 4) * 6, 0, 0]}><boxGeometry args={[0.3, 0.6, 40]} /><meshStandardMaterial color="#384467" /></mesh>
        ))}
        <mesh position={[0, 0.6, 0]} rotation={[-Math.PI / 2, 0, 0]}><planeGeometry args={[56, 40]} /><meshStandardMaterial color="#0b1430" side={THREE.DoubleSide} /></mesh>
      </group>
    );
  }
  return (
    <mesh position={[0, 6, 0]} scale={[1.55, 0.55, 1.05]}>
      <sphereGeometry args={[24, 32, 16, 0, Math.PI * 2, 0, Math.PI / 2]} />
      <meshStandardMaterial color="#0b1430" side={THREE.BackSide} roughness={1} />
    </mesh>
  );
}

function Snow({ count = 700 }) {
  const ref = useRef();
  const pos = useMemo(() => {
    const a = new Float32Array(count * 3);
    for (let i = 0; i < count; i += 1) {
      a[i * 3] = (Math.random() - 0.5) * 70;
      a[i * 3 + 1] = Math.random() * 30;
      a[i * 3 + 2] = (Math.random() - 0.5) * 50;
    }
    return a;
  }, [count]);
  useFrame((_, dt) => {
    const g = ref.current?.geometry;
    if (!g) return;
    const p = g.attributes.position;
    for (let i = 0; i < count; i += 1) {
      let y = p.getY(i) - dt * (1.2 + (i % 5) * 0.2);
      if (y < 0) y = 30;
      p.setY(i, y);
    }
    p.needsUpdate = true;
  });
  return (
    <points ref={ref}>
      <bufferGeometry><bufferAttribute attach="attributes-position" args={[pos, 3]} /></bufferGeometry>
      <pointsMaterial color="#ffffff" size={0.18} transparent opacity={0.85} />
    </points>
  );
}

function LightTowers({ colors }) {
  return [[-26, -18], [26, -18], [-26, 18], [26, 18]].map(([x, z], i) => (
    <group key={i} position={[x, 0, z]}>
      <mesh position={[0, 11, 0]}><boxGeometry args={[0.5, 22, 0.5]} /><meshStandardMaterial color="#39445e" /></mesh>
      <mesh position={[0, 22.4, 0]}><boxGeometry args={[3.4, 1.4, 0.5]} /><meshBasicMaterial color="#fffbe6" /></mesh>
      <pointLight position={[0, 21, 0]} intensity={60} distance={60} color={i % 2 ? "#fff3d6" : colors.secondary || "#ffffff"} />
    </group>
  ));
}

function JerseyBanner({ img, y = 7, z = -9 }) {
  const tex = useMemo(() => {
    if (!img) return null;
    const t = new THREE.Texture(img);
    t.colorSpace = THREE.SRGBColorSpace;
    t.needsUpdate = true;
    return t;
  }, [img]);
  const ref = useRef();
  useFrame((st) => {
    if (ref.current) ref.current.rotation.y = Math.sin(st.clock.elapsedTime * 0.6) * 0.18;
  });
  if (!tex) return null;
  return (
    <group ref={ref} position={[0, y, z]}>
      <mesh><planeGeometry args={[7, 7.7]} /><meshStandardMaterial map={tex} transparent side={THREE.DoubleSide} /></mesh>
      <mesh position={[0, 4.1, 0]}><boxGeometry args={[7.4, 0.15, 0.15]} /><meshStandardMaterial color="#cfd6e6" metalness={0.6} /></mesh>
    </group>
  );
}

function SpinBadge({ crestImg }) {
  const ref = useRef();
  const tex = useMemo(() => {
    if (!crestImg) return null;
    const t = new THREE.Texture(crestImg);
    t.colorSpace = THREE.SRGBColorSpace;
    t.needsUpdate = true;
    return t;
  }, [crestImg]);
  useFrame((_, dt) => {
    if (ref.current) ref.current.rotation.y += dt * 0.7;
  });
  if (!tex) return null;
  return (
    <group ref={ref}>
      <mesh><cylinderGeometry args={[1.62, 1.62, 0.22, 64]} /><meshStandardMaterial color="#071233" metalness={0.5} roughness={0.35} /></mesh>
      {[1, -1].map((s) => (
        <mesh key={s} position={[0, 0, s * 0.125]} rotation={[0, s < 0 ? Math.PI : 0, 0]}>
          <planeGeometry args={[3, 3]} />
          <meshStandardMaterial map={tex} transparent alphaTest={0.05} metalness={0.15} roughness={0.4} />
        </mesh>
      ))}
    </group>
  );
}

function Lights({ arena, colors, outdoor }) {
  if (outdoor) {
    return (
      <>
        <ambientLight intensity={0.35} color="#9fb6ff" />
        <hemisphereLight args={["#2b3f7a", "#0b1430", 0.5]} />
        <LightTowers colors={colors} />
      </>
    );
  }
  const warm = arena.lights === "warm";
  const cool = arena.lights === "cool";
  return (
    <>
      <ambientLight intensity={warm ? 0.55 : 0.45} color={warm ? "#ffe2b8" : cool ? "#cfe3ff" : "#ffffff"} />
      <directionalLight position={[8, 22, 10]} intensity={1.1} />
      {arena.lights === "show" ? (
        <>
          <spotLight position={[-14, 16, 0]} angle={0.5} penumbra={0.6} intensity={120} color={colors.primary} />
          <spotLight position={[14, 16, 0]} angle={0.5} penumbra={0.6} intensity={120} color={colors.secondary} />
        </>
      ) : null}
    </>
  );
}

function ArenaScene({ ident, arena, crest, logo, outdoor, jerseyImg, autoRotate, history }) {
  const crestImg = useCrestImg(crest, logo);
  const colors = ident.colors;
  const layout = useMemo(() => arenaLayout(arena), [arena]);
  const seatCols = useMemo(() => seatColors(arena, layout), [arena, layout]);
  const crowdCols = useMemo(() => crowdColors(arena, layout, ident), [arena, layout, ident]);
  if (!outdoor) {
    return <ArenaBuilding ident={ident} a={arena} crest={crest} logo={logo} layout={layout} seatCols={seatCols} crowdCols={crowdCols} history={history} jerseyImg={jerseyImg} autoRotate={autoRotate} />;
  }
  return (
    <>
      <color attach="background" args={[outdoor ? "#08102b" : arena.roof === "open" ? "#0d1a44" : "#050a1c"]} />
      {outdoor ? <fog attach="fog" args={["#08102b", 40, 95]} /> : null}
      <Lights arena={arena} colors={colors} outdoor={outdoor} />
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -0.02, 0]}>
        <planeGeometry args={[160, 160]} />
        <meshStandardMaterial color={outdoor ? "#2a3a2a" : "#0b1022"} roughness={1} />
      </mesh>
      <Rink arena={arena} colors={colors} crestImg={crestImg} abbr={ident.abbreviation} />
      <SeatingBowl arena={arena} outdoor={outdoor} />
      {!outdoor && arena.jumbotron && !jerseyImg ? <Jumbotron arena={arena} colors={colors} crestImg={crestImg} /> : null}
      {!outdoor ? <Banners arena={arena} crestImg={crestImg} /> : null}
      {!outdoor ? <Roof arena={arena} /> : null}
      {outdoor ? <Snow /> : null}
      {jerseyImg ? <JerseyBanner img={jerseyImg} y={outdoor ? 6.5 : 7} z={outdoor ? -2 : 0} /> : null}
      <OrbitControls makeDefault enablePan={false} minDistance={12} maxDistance={70} maxPolarAngle={Math.PI * 0.47} autoRotate={autoRotate} autoRotateSpeed={0.6} target={[0, 2, 0]} />
    </>
  );
}

function Stage3D({ children, camera }) {
  return (
    <Canvas dpr={[1, 1.5]} shadows={false} gl={{ antialias: true, preserveDrawingBuffer: true }} camera={camera}>
      {children}
    </Canvas>
  );
}

// ------------------------------------------------------------------ arena layout (shared by the 2D bowl and the 3D building)
const RX = 15;
const RZ = 6.4;
const FOOTPRINTS = {
  barn: { label: "Old barn", rows: 10, rise: 0.66, depth: 0.82, gap: 0.9, upper: false, blurb: "Compact and loud. Fans sit right on the glass." },
  urban: { label: "Steep urban bowl", rows: 13, rise: 0.8, depth: 0.82, gap: 1.2, upper: true, blurb: "Tall, tight and steep. Noise stays in the building." },
  modern: { label: "Wide modern arena", rows: 12, rise: 0.55, depth: 0.95, gap: 2.2, upper: true, blurb: "Comfortable sightlines, suites and space. A little quieter." },
  fieldhouse: { label: "Renovated fieldhouse", rows: 11, rise: 0.46, depth: 0.9, gap: 1.7, upper: false, blurb: "Low and long with heritage bones. Shallow ends." },
};
const SPOT_LABEL = { none: "Nowhere", w: "West end", e: "East end", n: "Far side", s: "Camera side" };
const CORNER_LABEL = { nw: "Far west", ne: "Far east", sw: "Near west", se: "Near east" };
const CUE_LABEL = { lights_down: "Lights down", tunnel: "Tunnel lit", projection: "Ice projection", intros: "Player intros", banner_drop: "Banner drop", lights_up: "Lights up" };
const NEUTRALS = ["#2B2F3A", "#5A6272", "#C9CED8", "#1E2A44", "#3D3A36", "#7B8494"];

function hash01(i) {
  let x = (i + 1) * 2654435761;
  x ^= x >>> 13;
  x = Math.imul(x, 1274126177);
  x ^= x >>> 16;
  return ((x >>> 0) % 10000) / 10000;
}

/** Points every `step` along a rounded rectangle (half sizes hx, hz, corner radius rc), with inward normals. */
function rrPoints(hx, hz, rc, step) {
  const r = Math.max(0.2, Math.min(rc, hz - 0.01, hx - 0.01));
  const sx = hx - r;
  const sz = hz - r;
  const segs = [
    { k: "line", L: 2 * sz, f: (t) => [hx, -sz + t, 1, 0] },
    { k: "arc", L: (Math.PI / 2) * r, f: (t) => { const a = t / r; return [sx + Math.cos(a) * r, sz + Math.sin(a) * r, Math.cos(a), Math.sin(a)]; } },
    { k: "line", L: 2 * sx, f: (t) => [sx - t, hz, 0, 1] },
    { k: "arc", L: (Math.PI / 2) * r, f: (t) => { const a = Math.PI / 2 + t / r; return [-sx + Math.cos(a) * r, sz + Math.sin(a) * r, Math.cos(a), Math.sin(a)]; } },
    { k: "line", L: 2 * sz, f: (t) => [-hx, sz - t, -1, 0] },
    { k: "arc", L: (Math.PI / 2) * r, f: (t) => { const a = Math.PI + t / r; return [-sx + Math.cos(a) * r, -sz + Math.sin(a) * r, Math.cos(a), Math.sin(a)]; } },
    { k: "line", L: 2 * sx, f: (t) => [-sx + t, -hz, 0, -1] },
    { k: "arc", L: (Math.PI / 2) * r, f: (t) => { const a = 1.5 * Math.PI + t / r; return [sx + Math.cos(a) * r, -sz + Math.sin(a) * r, Math.cos(a), Math.sin(a)]; } },
  ];
  const total = segs.reduce((t, s) => t + s.L, 0);
  const n = Math.max(8, Math.round(total / step));
  const out = [];
  for (let i = 0; i < n; i += 1) {
    let s = (i / n) * total;
    for (const seg of segs) {
      if (s <= seg.L || seg === segs[segs.length - 1]) {
        const [x, z, nx, nz] = seg.f(Math.min(s, seg.L));
        out.push({ x, z, nx, nz });
        break;
      }
      s -= seg.L;
    }
  }
  return { pts: out, total };
}

function partOf(x, z) {
  const ax = Math.abs(x);
  const az = Math.abs(z);
  if (ax <= RX && az > RZ) return z < 0 ? "n" : "s";
  if (az <= RZ && ax > RX) return x < 0 ? "w" : "e";
  return `${z < 0 ? "n" : "s"}${x < 0 ? "w" : "e"}`;
}

function sectionOf(x, z, n) {
  let th = Math.atan2(z / (RZ + 6), x / (RX + 6));
  if (th < 0) th += Math.PI * 2;
  const f = (th / (Math.PI * 2)) * n;
  return { idx: Math.floor(f) % n, edge: Math.min(f % 1, 1 - (f % 1)) };
}

/** Every seat block of the bowl: position, facing, section, tier, part (n/s/w/e or a corner), row. */
export function arenaLayout(a) {
  const fp = FOOTPRINTS[a.footprint] || FOOTPRINTS.modern;
  const k = Number(a.capacity || 18500) / 18500;
  const L = Math.max(6, Math.round(fp.rows * (0.6 + 0.4 * k)));
  const curved = a.corner_shape !== "square";
  const nSec = Math.max(8, Math.min(24, Number(a.aisle_count || 16)));
  const step = 0.95;
  const endRows = (side) => ({ wall: L + 5, suites: Math.ceil(L * 0.55), open: 0 }[a[`end_${side}`]] ?? (a.footprint === "fieldhouse" ? Math.ceil(L * 0.7) : L));
  const rowsFor = (part) => {
    if (part === "w" || part === "e") return endRows(part);
    if (part.length === 2) {
      const use = (a.corners || {})[part] || "seats";
      if (use === "open") return 0;
      return Math.max(Math.min(L, endRows(part[1]) || L), Math.ceil(L * 0.6));
    }
    return L;
  };
  const blocks = [];
  const maxRows = Math.max(L, endRows("w"), endRows("e"));
  for (let r = 0; r < maxRows; r += 1) {
    const d = fp.gap + r * fp.depth;
    const rc = curved ? Math.min(RZ + d - 0.1, 4 + d * 0.95) : 0.6 + d * 0.08;
    const { pts, total } = rrPoints(RX + d, RZ + d, rc, step);
    pts.forEach((p, i) => {
      const part = partOf(p.x, p.z);
      const rows = rowsFor(part);
      if (r >= rows) return;
      const use = part.length === 2 ? ((a.corners || {})[part] || "seats") : null;
      const wall = (part === "w" || part === "e") && a[`end_${part}`] === "wall";
      const rise = fp.rise * (wall ? 1.3 : 1);
      if (use === "tunnel" && r < 4) {
        const cx = Math.sign(p.x) * (RX + d * 0.7);
        const cz = Math.sign(p.z) * (RZ + d * 0.7);
        if (Math.hypot(p.x - cx, p.z - cz) < 2.2) return;
      }
      const { idx, edge } = sectionOf(p.x, p.z, nSec);
      const aisle = edge * (total / nSec) < 0.5;
      let kind = "seat";
      if (use === "deck" && r < 2) kind = "deck";
      else if (aisle) kind = "aisle";
      const fs = a.feature_stair;
      if (fs && fs !== "none" && part === fs && Math.abs(p.z) < 0.9) kind = "stair";
      if ((part === "w" || part === "e") && a[`end_${part}`] === "suites" && r >= rows - 1) kind = "suite";
      blocks.push({ x: p.x, z: p.z, nx: p.nx, nz: p.nz, y: 0.65 + r * rise, h: rise, w: step * 0.96, dd: fp.depth, tier: "L", row: r, rows, part, sec: `L${String(idx + 1).padStart(2, "0")}`, kind, i: blocks.length });
    });
  }
  const lowerTop = 0.65 + L * fp.rise;
  const upperOk = fp.upper && Number(a.overhang || 0) > 0.05;
  const Lu = upperOk ? Math.max(4, Math.round(L * 0.75 * (0.7 + 0.3 * k))) : 0;
  const d0 = fp.gap + (L - 1) * fp.depth - Number(a.overhang || 0) * 3.2;
  const y0 = lowerTop + 2.2;
  for (let r = 0; r < Lu; r += 1) {
    const d = d0 + r * fp.depth;
    const rc = curved ? Math.min(RZ + d - 0.1, 4 + d * 0.95) : 0.6 + d * 0.08;
    const { pts, total } = rrPoints(RX + d, RZ + d, rc, step);
    pts.forEach((p) => {
      const part = partOf(p.x, p.z);
      if ((part === "w" || part === "e") && ["wall", "open"].includes(a[`end_${part}`])) return;
      const { idx, edge } = sectionOf(p.x, p.z, nSec);
      const aisle = edge * (total / nSec) < 0.5;
      blocks.push({ x: p.x, z: p.z, nx: p.nx, nz: p.nz, y: y0 + r * fp.rise * 1.08, h: fp.rise * 1.08, w: step * 0.96, dd: fp.depth, tier: "U", row: r, rows: Lu, part, sec: `U${String(idx + 1).padStart(2, "0")}`, kind: aisle ? "aisle" : "seat", i: blocks.length });
    });
  }
  const top = blocks.reduce((t, b) => Math.max(t, b.y), lowerTop);
  const outer = fp.gap + (Math.max(maxRows, Lu ? L + Lu : 0)) * fp.depth + 1.5;
  return { blocks, L, Lu, lowerTop, upperY: y0, d0, top, outer, fp, nSec, step };
}

/** A text mosaic rasterised onto one stand: returns a block test. */
function mosaicTest(a, layout, textOverride) {
  const text = String(textOverride ?? a.mosaic_text ?? "").trim();
  if (!text || typeof document === "undefined") return null;
  const end = a.mosaic_end || "e";
  const blocks = layout.blocks.filter((b) => b.tier === "L" && b.part === end && b.kind !== "aisle");
  if (!blocks.length) return null;
  const isEnd = end === "w" || end === "e";
  const span = isEnd ? RZ : RX;
  const cols = Math.max(6, Math.round((2 * span) / layout.step));
  const rows = Math.max(...blocks.map((b) => b.rows));
  let cv;
  try {
    cv = document.createElement("canvas");
    cv.width = cols * 4;
    cv.height = rows * 4;
  } catch {
    return null;
  }
  const ctx = cv.getContext && cv.getContext("2d");
  if (!ctx) return null;
  ctx.fillStyle = "#000";
  ctx.fillRect(0, 0, cv.width, cv.height);
  ctx.fillStyle = "#fff";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  let size = cv.height * 0.95;
  ctx.font = `900 ${size}px "Luckiest Guy", Impact, sans-serif`;
  while (ctx.measureText(text).width > cv.width * 0.94 && size > 6) {
    size -= 2;
    ctx.font = `900 ${size}px "Luckiest Guy", Impact, sans-serif`;
  }
  ctx.fillText(text, cv.width / 2, cv.height / 2);
  let data;
  try {
    data = ctx.getImageData(0, 0, cv.width, cv.height).data;
  } catch {
    return null;
  }
  const on = new Set();
  blocks.forEach((b) => {
    // u runs left to right as a fan looks at the stand from centre ice
    const along = isEnd ? (end === "e" ? b.z : -b.z) : (end === "n" ? b.x : -b.x);
    const u = (along + span) / (2 * span);
    const v = 1 - (b.row + 0.5) / b.rows;
    const px = Math.floor(u * cv.width);
    const py = Math.floor(v * cv.height);
    if (px < 0 || py < 0 || px >= cv.width || py >= cv.height) return;
    if (data[(py * cv.width + px) * 4] > 110) on.add(b.i);
  });
  return on;
}

/** Seat colour for each block, in the order of layout.blocks. */
export function seatColors(a, layout, ev = null) {
  const mosaic = mosaicTest(a, layout, ev?.mosaic);
  const paint = a.seat_paint || {};
  return layout.blocks.map((b) => {
    if (b.kind === "suite") return "#1B2638";
    if (b.kind === "deck") return "#3A2E2A";
    if (b.kind === "stair") return a.stair_color || a.seat_accent;
    if (b.kind === "aisle") return a.seat_accent;
    if (mosaic && mosaic.has(b.i)) return ev?.mosaic ? (a.towel_color || a.mosaic_color) : a.mosaic_color;
    if (paint[b.sec]) return paint[b.sec];
    if (b.tier === "L" && a.supporters_spot !== "none" && b.part === a.supporters_spot) return a.supporters_color;
    return shade(a.seat_color, b.row % 2 ? -0.1 : 0);
  });
}

/** Who is in each seat: jersey colours, throwbacks, neutrals, towels on playoff nights. */
export function crowdColors(a, layout, ident, ev = null) {
  const c = ident.colors || {};
  const home = ident.uniforms?.home || {};
  const away = ident.uniforms?.away || {};
  const homePal = [home.body || c.primary, c.primary, home.body || c.primary, away.body || c.secondary, c.secondary];
  const throwPal = ["#F3E9D2", ident.uniforms?.heritage_classic?.body || "#F3E9D2", c.accent || "#C9A227"];
  const flagPal = ["#D52B1E", "#FFFFFF", "#0A3161", "#FFCD00", "#006AA7", "#FFFFFF"];
  const ph = Number(a.crowd_home ?? 70) / 100;
  const pt = Number(a.crowd_throwback ?? 10) / 100 + (ev?.kind === "rivalry" ? 0.25 : 0);
  return layout.blocks.map((b) => {
    if (b.kind !== "seat") return null;
    const h = hash01(b.i);
    const h2 = hash01(b.i + 7777);
    if (ev?.kind === "tournament") return flagPal[Math.floor(h2 * flagPal.length)];
    if (ev?.kind === "playoffs" && h < 0.9) return a.towel_color || "#FFFFFF";
    if (b.tier === "L" && a.supporters_spot !== "none" && b.part === a.supporters_spot) return h < 0.85 ? a.supporters_color : c.secondary;
    if (h < ph) return homePal[Math.floor(h2 * homePal.length)];
    if (h < ph + pt) return throwPal[Math.floor(h2 * throwPal.length)];
    return NEUTRALS[Math.floor(h2 * NEUTRALS.length)];
  });
}

/** The building on a given night: playoffs, rivalry, tournament, ceremony or a saved era. */
export function eventArena(arena, ev) {
  if (!ev || ev === "regular") return { a: arena, ev: null };
  if (ev.startsWith("era:")) {
    const era = (arena.eras || [])[Number(ev.slice(4))];
    return { a: era ? { ...arena, ...era.arena, eras: arena.eras, customized: true } : arena, ev: null, era };
  }
  const e = (arena.events || {})[ev] || {};
  if (ev === "playoffs") return { a: arena, ev: { kind: "playoffs", ribbon: e.slogan || "PLAYOFF HOCKEY", mosaic: e.mosaic || "" } };
  if (ev === "rivalry") return { a: arena, ev: { kind: "rivalry", ribbon: `RIVALRY NIGHT${e.opponent ? ` vs ${e.opponent}` : ""}`.toUpperCase(), banner: e.banner } };
  if (ev === "tournament") {
    const name = (e.name || "World Juniors").toUpperCase();
    return {
      a: { ...arena, board_ads: Array.from({ length: 12 }, () => ({ name, color: "#0B1430", text: "#FFFFFF" })), redline_motif: "none", nz_marks: true, nz_text: name.slice(0, 16), supporters_spot: "none", mosaic_text: "" },
      ev: { kind: "tournament", ribbon: name, flags: e.flags || [], neutral: e.neutral !== false, name },
    };
  }
  if (ev === "ceremony") return { a: { ...arena, light_lower: 25, light_upper: 20 }, ev: { kind: "ceremony", ribbon: `${(e.kind || "retirement").toUpperCase()} NIGHT${e.honoree ? ` · ${e.honoree.toUpperCase()}` : ""}`, ceremony: e.kind || "retirement" } };
  return { a: arena, ev: null };
}

export function arenaSuggestedAds(city) {
  const c = String(city || "City").split(" ")[0];
  return [
    `${c} Dairy`, "Northside Hardware", `${c} Credit Union`, "Pucks & Pints", "Rink Rat Pizza", "Blue Line Auto",
    `${c} Brewing Co.`, "Hat Trick Tires", "Five Hole Fitness", `Old ${c} Bakery`, "Crease Dental", "Overtime Diner",
  ].map((name, i) => ({ name, color: ["#FFFFFF", "#0B1430", "#D3242C", "#FFE23A", "#1E4FD8", "#0E3B2E"][i % 6], text: ["#071233", "#FFFFFF", "#FFFFFF", "#071233", "#FFFFFF", "#FFFFFF"][i % 6] }));
}

/** Twelve board segments: four along each side, two at each end. */
function boardSegments() {
  const segs = [];
  for (let i = 0; i < 4; i += 1) segs.push({ side: "n", x0: -RX + 4 + i * ((2 * RX - 8) / 4), x1: -RX + 4 + (i + 1) * ((2 * RX - 8) / 4) });
  for (let i = 0; i < 4; i += 1) segs.push({ side: "s", x0: -RX + 4 + i * ((2 * RX - 8) / 4), x1: -RX + 4 + (i + 1) * ((2 * RX - 8) / 4) });
  for (const side of ["w", "e"]) for (let i = 0; i < 2; i += 1) segs.push({ side, z0: -RZ + 2 + i * (RZ - 2), z1: -RZ + 2 + (i + 1) * (RZ - 2) });
  return segs;
}

// ------------------------------------------------------------------ arena 2D views
/** Top-down bowl: every seat block drawn on a canvas, labels and picking on top. */
function BowlPlan({ a, layout, colors, crowd, sel, onPick, showCrowd, tier }) {
  const cvRef = useRef(null);
  const W = RX + layout.outer + 2;
  const H = RZ + layout.outer + 2;
  const S = 12;
  const vw = Math.round(2 * W * S);
  const vh = Math.round(2 * H * S);
  const toPx = (x, z) => [(x + W) * S, (z + H) * S];
  const visible = (b) => tier === "both" || b.tier === tier;
  useEffect(() => {
    const cv = cvRef.current;
    if (!cv || !cv.getContext) return;
    const ctx = cv.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, vw, vh);
    ctx.fillStyle = "#0b1430";
    ctx.fillRect(0, 0, vw, vh);
    const order = [...layout.blocks].sort((p, q) => (p.tier === q.tier ? 0 : p.tier === "L" ? -1 : 1));
    order.forEach((b) => {
      if (!visible(b)) return;
      const [px, py] = toPx(b.x, b.z);
      ctx.save();
      ctx.translate(px, py);
      ctx.rotate(Math.atan2(b.nz, b.nx));
      ctx.globalAlpha = tier === "both" && b.tier === "U" ? 0.82 : 1;
      ctx.fillStyle = colors[b.i] || "#333";
      ctx.fillRect(-b.dd * S * 0.5, -b.w * S * 0.5, b.dd * S * 0.94, b.w * S * 0.94);
      const cr = showCrowd ? crowd?.[b.i] : null;
      if (cr) {
        ctx.fillStyle = cr;
        ctx.beginPath();
        ctx.arc(0, 0, b.w * S * 0.24, 0, Math.PI * 2);
        ctx.fill();
      }
      if (sel?.t === "section" && sel.id === b.sec) {
        ctx.strokeStyle = "#FFE23A";
        ctx.lineWidth = 2;
        ctx.strokeRect(-b.dd * S * 0.5, -b.w * S * 0.5, b.dd * S * 0.94, b.w * S * 0.94);
      }
      ctx.restore();
    });
    // the sheet
    const [ix, iy] = toPx(-RX, -RZ);
    ctx.fillStyle = a.rail_color || "#1E3A8A";
    ctx.beginPath();
    ctx.roundRect?.(ix - 6, iy - 6, 2 * RX * S + 12, 2 * RZ * S + 12, 4 * S + 6);
    ctx.fill();
    ctx.fillStyle = a.ice_tint || "#EAF6FF";
    ctx.beginPath();
    ctx.roundRect?.(ix, iy, 2 * RX * S, 2 * RZ * S, 4 * S);
    ctx.fill();
    ctx.fillStyle = a.center_line || "#D3242C";
    ctx.fillRect(W * S - 2, iy, 4, 2 * RZ * S);
    ctx.fillStyle = "#1E4FD8";
    [-3.75, 3.75].forEach((x) => ctx.fillRect((x + W) * S - 3, iy, 6, 2 * RZ * S));
  }, [a, layout, colors, crowd, sel, showCrowd, tier, vw, vh]); // eslint-disable-line react-hooks/exhaustive-deps

  const pick = (e) => {
    const r = e.currentTarget.getBoundingClientRect();
    const x = ((e.clientX - r.left) / r.width) * vw / S - W;
    const z = ((e.clientY - r.top) / r.height) * vh / S - H;
    if (Math.abs(x) < RX && Math.abs(z) < RZ) { onPick({ t: "ice" }); return; }
    let best = null;
    let bd = 1.4;
    layout.blocks.forEach((b) => {
      if (!visible(b)) return;
      const dd = Math.hypot(b.x - x, b.z - z) - (b.tier === "U" && tier === "both" ? 0.25 : 0);
      if (dd < bd) { bd = dd; best = b; }
    });
    if (best) onPick({ t: "section", id: best.sec, part: best.part, tier: best.tier });
    else onPick(null);
  };
  const lab = (x, z, text, cls = "") => {
    const [px, py] = toPx(x, z);
    return <text x={px} y={py} className={`as-plan__lab ${cls}`} textAnchor="middle">{text}</text>;
  };
  const tunnelXZ = (spot) => ({ nw: [-RX - 1.5, -RZ - 1.5], ne: [RX + 1.5, -RZ - 1.5], sw: [-RX - 1.5, RZ + 1.5], se: [RX + 1.5, RZ + 1.5], n: [0, -RZ - 1.2], s: [0, RZ + 1.2] }[spot] || [0, 0]);
  const edgeLab = layout.fp.gap + layout.L * layout.fp.depth * 0.55;
  return (
    <div className="as-plan">
      <canvas ref={cvRef} width={vw} height={vh} />
      <svg viewBox={`0 0 ${vw} ${vh}`} onClick={pick}>
        {lab(-RX - edgeLab, 0.6, a.stand_w || (a.end_w === "open" ? "OPEN END" : "WEST END"))}
        {lab(RX + edgeLab, 0.6, a.stand_e || (a.end_e === "open" ? "OPEN END" : "EAST END"))}
        {a.supporters_spot !== "none" ? lab(...({ w: [-RX - edgeLab, -2], e: [RX + edgeLab, -2], n: [0, -RZ - edgeLab], s: [0, RZ + edgeLab] }[a.supporters_spot]), (a.supporters_name || "SUPPORTERS").toUpperCase(), "is-sup") : null}
        {lab(...tunnelXZ(a.tunnel_home), "HOME ▸", "is-tun")}
        {lab(...tunnelXZ(a.tunnel_away), "◂ AWAY", "is-tun")}
        {Object.entries(a.corners || {}).map(([k, v]) => (v !== "seats" ? <g key={k}>{lab(...({ nw: [-RX - 3, -RZ - 3], ne: [RX + 3, -RZ - 3], sw: [-RX - 3, RZ + 3], se: [RX + 3, RZ + 3] }[k]), v.toUpperCase(), "is-corner")}</g> : null))}
        {lab(0, -RZ - layout.outer + 0.6, "FAR SIDE · BENCHES", "is-dim")}
        {lab(0, RZ + layout.outer - 0.2, "CAMERA SIDE · PENALTY BOXES", "is-dim")}
        {sel?.t === "section" ? lab(0, 0.5, `SECTION ${sel.id}`, "is-sel") : null}
      </svg>
    </div>
  );
}

const MAPLE_D = "M0,-1 L0.2,-0.55 L0.55,-0.7 L0.42,-0.2 L0.85,-0.25 L0.6,0.1 L0.75,0.3 L0.12,0.25 L0.15,0.75 L0,0.62 L-0.15,0.75 L-0.12,0.25 L-0.75,0.3 L-0.6,0.1 L-0.85,-0.25 L-0.42,-0.2 L-0.55,-0.7 L-0.2,-0.55 Z";

/** Overhead ice sheet with boards, sponsor segments, benches and the centre-ice composition. */
function IcePlan({ a, ident, crest, logo, wear = "opening", sel, onPick, ev, iceOnly = false }) {
  const S = 30;
  const W = RX + 2.4;
  const H = RZ + 2.8;
  const X = (x) => (x + W) * S;
  const Y = (z) => (z + H) * S;
  const c = ident.colors || {};
  const blue = "#1E4FD8";
  const red = a.center_line || "#D3242C";
  const segs = boardSegments();
  const ads = a.board_ads || [];
  const scale = Number(a.ice_logo_scale || 1);
  const abbr = ident.abbreviation || (ident.nickname || "").slice(0, 3).toUpperCase();
  const motif = a.redline_motif || "none";
  const motifs = [];
  if (motif !== "none") {
    for (let z = -RZ + 0.5; z <= RZ - 0.4; z += 0.55) {
      if (Math.abs(z) < 2.3 * scale && a.ice_logo !== "none") continue;
      const cx = X(0);
      const cy = Y(z);
      const k = `${z}`;
      if (motif === "diamonds") motifs.push(<rect key={k} x={cx - 3} y={cy - 3} width="6" height="6" transform={`rotate(45 ${cx} ${cy})`} fill="#fff" />);
      else if (motif === "dots") motifs.push(<circle key={k} cx={cx} cy={cy} r="2.8" fill="#fff" />);
      else if (motif === "stars") motifs.push(<path key={k} d={STAR_D(cx, cy, 4.4)} fill="#fff" />);
      else if (motif === "leaves") motifs.push(<path key={k} d={MAPLE_D} transform={`translate(${cx} ${cy}) scale(4.4)`} fill="#fff" />);
      else if (motif === "initials") motifs.push(<text key={k} x={cx} y={cy + 3.5} textAnchor="middle" fontSize="9" fontWeight="900" fill="#fff" fontFamily="Nunito, sans-serif">{abbr.slice(0, 1)}</text>);
    }
  }
  const scratches = wear === "fresh" ? 0 : wear === "late" ? 260 : 70;
  const lineW = motif !== "none" ? 0.38 : 0.2;
  const centre = () => {
    const kind = ev?.kind === "tournament" && ev.neutral ? "tournament" : a.ice_logo;
    const sz = 4.6 * scale * S;
    if (kind === "none") return null;
    if (kind === "tournament") return <text x={X(0)} y={Y(0) + 10} textAnchor="middle" fontFamily='"Luckiest Guy", sans-serif' fontSize={sz * 0.16} fill="#0B1430" stroke="#fff" strokeWidth="3" paintOrder="stroke fill">{ev.name}</text>;
    if (kind === "wordmark") return <text x={X(0)} y={Y(0) + sz * 0.1} textAnchor="middle" fontFamily='"Luckiest Guy", sans-serif' fontSize={sz * 0.3} fill={c.primary} stroke="#fff" strokeWidth="4" paintOrder="stroke fill">{(ident.nickname || abbr).toUpperCase()}</text>;
    if (kind === "twin") {
      return (
        <g>
          <g transform={`translate(${X(-2.1 * scale)} ${Y(0)}) scale(-1 1) translate(${-X(-2.1 * scale)} ${-Y(0)})`}><CrestInline crest={crest} logo={logo} x={X(-2.1 * scale)} y={Y(0)} size={sz * 0.62} id="ice-tw1" /></g>
          <CrestInline crest={crest} logo={logo} x={X(2.1 * scale)} y={Y(0)} size={sz * 0.62} id="ice-tw2" />
        </g>
      );
    }
    if (kind === "ring") {
      const r = 2.25 * S * 0.86;
      const id = "ice-ring-path";
      return (
        <g>
          <defs><path id={id} d={`M${X(0) - r},${Y(0)} a${r},${r} 0 1,1 ${2 * r},0 a${r},${r} 0 1,1 ${-2 * r},0`} /></defs>
          <circle cx={X(0)} cy={Y(0)} r={r + 12} fill={c.primary} opacity="0.9" />
          <circle cx={X(0)} cy={Y(0)} r={r - 10} fill={a.ice_tint} />
          <text fontFamily='"Luckiest Guy", sans-serif' fontSize="15" fill="#fff" letterSpacing="2"><textPath href={`#${id}`} startOffset="2%">{`${String(ident.name || "").toUpperCase()} • ${String(ident.city || "").toUpperCase()} • `}</textPath></text>
          <CrestInline crest={crest} logo={logo} x={X(0)} y={Y(0)} size={sz * 0.55 * 0.8} id="ice-ring" />
        </g>
      );
    }
    return (
      <g>
        <CrestInline crest={crest} logo={logo} x={X(0)} y={Y(0)} size={sz * 0.8} id="ice-c" />
        {kind === "anniversary" ? (
          <g>
            <rect x={X(0) - sz * 0.42} y={Y(0) + sz * 0.36} width={sz * 0.84} height={sz * 0.16} rx="6" fill={c.secondary} stroke="#071233" strokeWidth="2" />
            <text x={X(0)} y={Y(0) + sz * 0.48} textAnchor="middle" fontFamily='"Luckiest Guy", sans-serif' fontSize={sz * 0.11} fill="#071233">{`${new Date().getFullYear()} ANNIVERSARY`}</text>
          </g>
        ) : null}
      </g>
    );
  };
  const segRect = (sg) => (sg.side === "n" || sg.side === "s"
    ? { x: X(sg.x0), y: sg.side === "n" ? Y(-RZ) - 0.62 * S : Y(RZ) + 0.1 * S, w: (sg.x1 - sg.x0) * S, h: 0.52 * S }
    : { x: sg.side === "w" ? X(-RX) - 0.62 * S : X(RX) + 0.1 * S, y: Y(sg.z0), w: 0.52 * S, h: (sg.z1 - sg.z0) * S });
  return (
    <svg className="as-ice" xmlns="http://www.w3.org/2000/svg" viewBox={iceOnly ? `${X(-RX)} ${Y(-RZ)} ${2 * RX * S} ${2 * RZ * S}` : `0 0 ${2 * W * S} ${2 * H * S}`}
      width={iceOnly ? 2 * RX * S * 2 : undefined} height={iceOnly ? 2 * RZ * S * 2 : undefined} onClick={() => onPick?.(null)}>
      <defs>
        <linearGradient id="as-sheen" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor="#fff" stopOpacity={0.05 + Number(a.ice_sheen ?? 0.5) * 0.35} />
          <stop offset=".5" stopColor="#fff" stopOpacity="0" />
          <stop offset="1" stopColor="#fff" stopOpacity={0.04 + Number(a.ice_sheen ?? 0.5) * 0.2} />
        </linearGradient>
        <clipPath id="as-iceclip"><rect x={X(-RX)} y={Y(-RZ)} width={2 * RX * S} height={2 * RZ * S} rx={4 * S} /></clipPath>
      </defs>
      <rect width={2 * W * S} height={2 * H * S} fill="#0b1430" />
      {/* benches far side, penalty boxes camera side */}
      {[[-5.2, -1.2], [1.2, 5.2]].map(([x0, x1], i) => (
        <g key={i} className="as-hit" onClick={(e) => { e.stopPropagation(); onPick?.({ t: "bench" }); }}>
          <rect x={X(x0)} y={Y(-RZ) - 1.9 * S} width={(x1 - x0) * S} height={1.1 * S} rx="4" fill={a.bench_color} stroke="#071233" strokeWidth="2" />
          <rect x={X(x0) + 4} y={Y(-RZ) - 1.75 * S} width={(x1 - x0) * S - 8} height={0.35 * S} fill={a.bench_seat} />
          {a.bench_wordmark ? <text x={X((x0 + x1) / 2)} y={Y(-RZ) - 1.0 * S} textAnchor="middle" fontSize="13" fontFamily='"Luckiest Guy", sans-serif' fill="#fff">{(ident.nickname || abbr).toUpperCase()}</text> : null}
        </g>
      ))}
      {[[-2.2, -0.4], [0.4, 2.2]].map(([x0, x1], i) => <rect key={i} x={X(x0)} y={Y(RZ) + 0.85 * S} width={(x1 - x0) * S} height={0.9 * S} rx="3" fill="#2A3350" stroke={a.glass_tint} strokeWidth="2" />)}
      {/* boards, rail and kickplate */}
      <rect x={X(-RX) - 0.7 * S} y={Y(-RZ) - 0.7 * S} width={2 * (RX + 0.7) * S} height={2 * (RZ + 0.7) * S} rx={(4 + 0.7) * S} fill={a.rail_color} />
      <rect x={X(-RX) - 0.18 * S} y={Y(-RZ) - 0.18 * S} width={2 * (RX + 0.18) * S} height={2 * (RZ + 0.18) * S} rx={(4 + 0.18) * S} fill={a.kick_color} />
      {segs.map((sg, i) => {
        const r = segRect(sg);
        const ad = ads[i];
        const on = sel?.t === "ad" && sel.i === i;
        const vertical = sg.side === "w" || sg.side === "e";
        return (
          <g key={i} className="as-hit" onClick={(e) => { e.stopPropagation(); onPick?.({ t: "ad", i }); }}>
            <rect x={r.x} y={r.y} width={r.w} height={r.h} fill={ad?.name ? ad.color : "#F4F6FB"} stroke={on ? "#FFE23A" : "#071233"} strokeWidth={on ? 4 : 1.5} />
            <text x={r.x + r.w / 2} y={r.y + r.h / 2 + 4} textAnchor="middle" fontSize="11" fontWeight="900" fontFamily="Nunito, sans-serif" fill={ad?.name ? ad.text : "#9aa3b5"}
              transform={vertical ? `rotate(${sg.side === "w" ? -90 : 90} ${r.x + r.w / 2} ${r.y + r.h / 2})` : undefined}>{ad?.name ? ad.name.toUpperCase() : "+ SPONSOR"}</text>
          </g>
        );
      })}
      <rect x={X(RX) + 0.05 * S} y={Y(RZ - 1.6)} width={0.6 * S} height={1.2 * S} fill={a.gate_color} stroke="#071233" strokeWidth="1.5" />
      {/* the ice */}
      <g clipPath="url(#as-iceclip)" className="as-hit" onClick={(e) => { e.stopPropagation(); onPick?.({ t: "ice" }); }}>
        <rect x={X(-RX)} y={Y(-RZ)} width={2 * RX * S} height={2 * RZ * S} fill={a.ice_tint} />
        <rect x={X(-0.1 - lineW / 2)} y={Y(-RZ)} width={lineW * S} height={2 * RZ * S} fill={red} />
        {motifs}
        {[-3.75, 3.75].map((x) => <rect key={x} x={X(x) - 0.15 * S} y={Y(-RZ)} width={0.3 * S} height={2 * RZ * S} fill={blue} />)}
        {[-13.35, 13.35].map((x) => <rect key={x} x={X(x) - 0.05 * S} y={Y(-RZ)} width={0.1 * S} height={2 * RZ * S} fill={red} />)}
        {[-13.35, 13.35].map((x) => <path key={`cr${x}`} d={`M${X(x)},${Y(-0.9)} A${0.9 * S},${0.9 * S} 0 0,${x < 0 ? 1 : 0} ${X(x)},${Y(0.9)} Z`} fill="#7FB8FF" opacity="0.6" stroke={red} strokeWidth="2" />)}
        {[-13.35, 13.35].map((x) => <rect key={`net${x}`} x={X(x) + (x < 0 ? -0.6 * S : 0)} y={Y(-0.45)} width={0.6 * S} height={0.9 * S} fill="none" stroke={red} strokeWidth="3" />)}
        {[[-10.35, -3.3], [-10.35, 3.3], [10.35, -3.3], [10.35, 3.3]].map(([x, z], i) => (
          <g key={i}>
            {a.circle_detail === "ring" ? <circle cx={X(x)} cy={Y(z)} r={2.55 * S} fill="none" stroke={c.secondary} strokeWidth="3" opacity="0.7" /> : null}
            {a.circle_detail === "heritage" ? <circle cx={X(x)} cy={Y(z)} r={2.4 * S} fill="none" stroke={c.primary} strokeWidth="2" strokeDasharray="4 8" opacity="0.6" /> : null}
            <circle cx={X(x)} cy={Y(z)} r={2.25 * S} fill="none" stroke={red} strokeWidth="2.5" />
            <circle cx={X(x)} cy={Y(z)} r="6" fill={red} />
          </g>
        ))}
        {[[-3, -3.3], [-3, 3.3], [3, -3.3], [3, 3.3]].map(([x, z], i) => <circle key={i} cx={X(x)} cy={Y(z)} r="6" fill={red} />)}
        <circle cx={X(0)} cy={Y(0)} r={2.25 * S} fill="none" stroke={blue} strokeWidth="3" />
        {centre()}
        <rect x={X(-0.1 - lineW / 2)} y={Y(-RZ)} width={lineW * S} height={2 * RZ * S} fill={red} opacity="0.35" pointerEvents="none" />
        {a.nz_marks && a.nz_text ? [[-1, -RZ + 1.2, 0], [1, RZ - 1.2, 180]].map(([k, z, rot]) => (
          <text key={k} x={X(0)} y={Y(z)} transform={`rotate(${rot} ${X(0)} ${Y(z)})`} textAnchor="middle" fontSize="16" fontFamily='"Luckiest Guy", sans-serif' fill={c.primary} opacity="0.55" letterSpacing="3">{String(a.nz_text).toUpperCase()}</text>
        )) : null}
        {Array.from({ length: scratches }).map((_, i) => {
          const x = -RX + hash01(i) * 2 * RX;
          const z = -RZ + hash01(i + 400) * 2 * RZ;
          const len = 0.4 + hash01(i + 900) * 1.6;
          const ang = (hash01(i + 1300) - 0.5) * 1.4;
          return <line key={i} x1={X(x)} y1={Y(z)} x2={X(x + Math.cos(ang) * len)} y2={Y(z + Math.sin(ang) * len)} stroke="#fff" strokeOpacity="0.55" strokeWidth="1" />;
        })}
        {wear === "late" ? [-13.35, 13.35].map((x) => <ellipse key={x} cx={X(x)} cy={Y(0)} rx={1.2 * S} ry={0.8 * S} fill="#fff" opacity="0.5" />) : null}
        <rect x={X(-RX)} y={Y(-RZ)} width={2 * RX * S} height={2 * RZ * S} fill="url(#as-sheen)" pointerEvents="none" />
      </g>
    </svg>
  );
}

/** The scoreboard face (also painted onto the 3D board). */
function drawScoreFace(ctx, w, h, { a, ident, away = "VIS", state = {} }) {
  const c = ident.colors || {};
  const face = a.board_face || "classic";
  const home = (ident.abbreviation || "HOM").slice(0, 3).toUpperCase();
  const F = (s) => `900 ${Math.round(h * s)}px "Luckiest Guy", Impact, sans-serif`;
  const M = (s) => `700 ${Math.round(h * s)}px ui-monospace, Menlo, monospace`;
  ctx.fillStyle = "#050914";
  ctx.fillRect(0, 0, w, h);
  ctx.fillStyle = "rgba(255,255,255,.04)";
  for (let x = 0; x < w; x += 4) ctx.fillRect(x, 0, 1, h);
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  if (state.goal) {
    ctx.fillStyle = c.primary || "#D3242C";
    ctx.fillRect(0, 0, w, h);
    ctx.font = F(0.42);
    ctx.fillStyle = "#fff";
    ctx.fillText("GOAL!", w / 2, h * 0.5);
    return;
  }
  if (state.message) {
    ctx.fillStyle = c.primary || "#0B1430";
    ctx.fillRect(0, h * 0.3, w, h * 0.4);
    ctx.font = F(0.16);
    ctx.fillStyle = "#fff";
    ctx.fillText(state.message, w / 2, h * 0.5);
    return;
  }
  const score = (team, s, x, col) => {
    ctx.fillStyle = col;
    ctx.fillRect(x - w * 0.17, h * 0.08, w * 0.34, h * 0.16);
    ctx.font = F(0.12);
    ctx.fillStyle = "#fff";
    ctx.fillText(team, x, h * 0.165);
    ctx.font = M(face === "modern" ? 0.3 : 0.36);
    ctx.fillStyle = "#FFD23A";
    ctx.fillText(String(s), x, h * (face === "modern" ? 0.42 : 0.47));
  };
  score(away, state.away ?? 1, w * 0.2, "#33415e");
  score(home, state.home ?? 2, w * 0.8, c.primary || "#0B1430");
  ctx.font = M(face === "modern" ? 0.15 : 0.2);
  ctx.fillStyle = "#FF5A3A";
  ctx.fillText(state.clock || "12:47", w / 2, h * 0.3);
  ctx.font = F(0.08);
  ctx.fillStyle = "#cfe0ff";
  ctx.fillText(`PERIOD ${state.period || 2}`, w / 2, h * 0.48);
  if (face === "stats") {
    const rows = [["SHOTS", 18, 24], ["FACEOFFS", "44%", "56%"], ["HITS", 21, 17]];
    ctx.font = F(0.07);
    rows.forEach(([lab, av, hv], i) => {
      const y = h * (0.66 + i * 0.1);
      ctx.fillStyle = "#cfe0ff";
      ctx.fillText(lab, w / 2, y);
      ctx.fillStyle = "#fff";
      ctx.fillText(String(av), w * 0.2, y);
      ctx.fillText(String(hv), w * 0.8, y);
    });
  } else if (face === "modern") {
    ctx.fillStyle = "#0e1a3a";
    ctx.fillRect(w * 0.36, h * 0.58, w * 0.28, h * 0.36);
    ctx.fillStyle = "#33415e";
    ctx.beginPath();
    ctx.arc(w * 0.5, h * 0.7, h * 0.07, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillRect(w * 0.44, h * 0.78, w * 0.12, h * 0.14);
    ctx.font = F(0.06);
    ctx.fillStyle = "#fff";
    ctx.fillText("#19 · 2G 1A", w * 0.5, h * 0.62);
    ctx.font = F(0.07);
    ctx.fillStyle = "#cfe0ff";
    ctx.fillText("SOG 18", w * 0.2, h * 0.66);
    ctx.fillText("SOG 24", w * 0.8, h * 0.66);
  } else {
    ctx.font = F(0.07);
    ctx.fillStyle = "#cfe0ff";
    ctx.fillText("SHOTS", w * 0.5, h * 0.64);
    ctx.font = M(0.1);
    ctx.fillStyle = "#fff";
    ctx.fillText("18", w * 0.38, h * 0.64);
    ctx.fillText("24", w * 0.62, h * 0.64);
  }
  // penalty timers: both must stay readable on a two-man advantage
  const pens = state.pp2 ? [["#4", "1:12"], ["#22", "2:00"]] : state.pp1 ? [["#4", "1:12"]] : [];
  ctx.font = F(0.065);
  pens.forEach(([no, t], i) => {
    const y = h * (0.78 + i * 0.1);
    ctx.fillStyle = "#3a1010";
    ctx.fillRect(w * 0.04, y - h * 0.045, w * 0.3, h * 0.09);
    ctx.fillStyle = "#FF8A7A";
    ctx.fillText(`${no}  ${t}`, w * 0.19, y);
  });
  if (pens.length) {
    ctx.font = F(0.06);
    ctx.fillStyle = "#FFE23A";
    ctx.fillText(pens.length === 2 ? "5 ON 3" : "POWER PLAY", w * 0.8, h * 0.9);
  }
}

function ScoreFace({ a, ident, state }) {
  const ref = useRef(null);
  useEffect(() => {
    const cv = ref.current;
    const ctx = cv?.getContext?.("2d");
    if (ctx) drawScoreFace(ctx, cv.width, cv.height, { a, ident, state });
  }, [a, ident, state]);
  return <canvas ref={ref} className={`as-face as-face--${a.board}`} width="960" height="540" />;
}

const STATUE_D = {
  cup: "M-10,40 L-8,6 L-16,-14 L-12,-40 L-4,-34 L-6,-14 L0,-22 L6,-14 L4,-34 L12,-40 L16,-14 L8,6 L10,40 Z M-13,-54 a5,5 0 1,1 10,0 a5,5 0 1,1 -10,0 M3,-54 a5,5 0 1,1 10,0 a5,5 0 1,1 -10,0",
  shot: "M-12,40 L-6,4 L-14,-18 L-2,-30 L10,-20 L4,2 L12,40 Z M-4,-44 a7,7 0 1,1 14,0 a7,7 0 1,1 -14,0 M10,-20 L34,14 L38,12 L14,-22 Z",
  salute: "M-10,40 L-8,2 L-12,-24 L12,-24 L8,2 L10,40 Z M-7,-38 a7,7 0 1,1 14,0 a7,7 0 1,1 -14,0 M12,-24 L22,-48 L27,-46 L18,-20 Z",
};

/** Front elevation: façade, lettering, marquee, gates, statue and plaza on a winter night. */
function FacadeView({ a, ident, crest, logo }) {
  const c = ident.colors || {};
  const mat = a.facade_style || "modern";
  const name = String(a.name || "ARENA").toUpperCase();
  const plaza = a.plaza || [];
  const gates = (a.gates || []).map((g, i) => g || `GATE ${i + 1}`);
  const letterFont = a.lettering === "script" ? '"Brush Script MT", "Segoe Script", cursive' : '"Luckiest Guy", sans-serif';
  const statueX = a.statue_spot === "plaza" ? 820 : 500;
  return (
    <svg className="as-facade" viewBox="0 0 1000 560">
      <defs>
        <linearGradient id="as-sky" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stopColor="#060a24" /><stop offset="1" stopColor="#1b2a66" /></linearGradient>
        <pattern id="as-brick" width="24" height="12" patternUnits="userSpaceOnUse"><rect width="24" height="12" fill="#7a2e22" /><path d="M0,0 H24 M0,6 H24 M0,0 V6 M12,6 V12" stroke="#4a1a12" strokeWidth="1.2" /></pattern>
        <pattern id="as-glass" width="40" height="40" patternUnits="userSpaceOnUse"><rect width="40" height="40" fill="#1d3a6b" /><path d="M0,0 V40 M0,0 H40" stroke="#9ec3ff" strokeWidth="1.5" opacity=".55" /><rect x="4" y="6" width="14" height="22" fill="#ffd27a" opacity=".25" /></pattern>
        <pattern id="as-deco" width="30" height="60" patternUnits="userSpaceOnUse"><rect width="30" height="60" fill="#c8b48a" /><rect x="12" width="6" height="60" fill="#a8935f" /></pattern>
        <pattern id="as-panel" width="60" height="30" patternUnits="userSpaceOnUse"><rect width="60" height="30" fill="#3d4a66" /><path d="M0,0 H60 M0,0 V30" stroke="#5c6c8f" strokeWidth="2" /></pattern>
        <filter id="as-glow"><feGaussianBlur stdDeviation="3" result="b" /><feMerge><feMergeNode in="b" /><feMergeNode in="SourceGraphic" /></feMerge></filter>
      </defs>
      <rect width="1000" height="560" fill="url(#as-sky)" />
      {Array.from({ length: 40 }).map((_, i) => <circle key={i} cx={hash01(i) * 1000} cy={hash01(i + 50) * 160} r="1.2" fill="#fff" opacity=".6" />)}
      {mat === "modern" ? <path d="M80,420 L80,170 Q500,60 920,170 L920,420 Z" fill="url(#as-panel)" stroke="#071233" strokeWidth="4" /> : null}
      {mat === "glass" ? <path d="M90,420 L90,150 L910,150 L910,420 Z" fill="url(#as-glass)" stroke="#071233" strokeWidth="4" /> : null}
      {mat === "brick" ? <path d="M90,420 L90,170 L240,170 L240,140 L760,140 L760,170 L910,170 L910,420 Z" fill="url(#as-brick)" stroke="#071233" strokeWidth="4" /> : null}
      {mat === "deco" ? <path d="M100,420 L100,190 L200,190 L200,160 L300,160 L300,120 L700,120 L700,160 L800,160 L800,190 L900,190 L900,420 Z" fill="url(#as-deco)" stroke="#071233" strokeWidth="4" /> : null}
      <text x="500" y={mat === "modern" ? 200 : 205} textAnchor="middle" fontFamily={letterFont} fontSize={name.length > 18 ? 40 : 52} fill={a.lettering === "neon" ? a.marquee_color : "#fff"}
        stroke={a.lettering === "neon" ? "none" : "#071233"} strokeWidth="3" paintOrder="stroke fill" filter={a.lettering === "neon" ? "url(#as-glow)" : undefined}>{name}</text>
      <CrestInline crest={crest} logo={logo} x={500} y={262} size={70} id="fac-crest" />
      <g>
        <rect x="330" y="300" width="340" height="44" rx="6" fill="#0b1022" stroke={a.marquee_color} strokeWidth="4" />
        {Array.from({ length: 24 }).map((_, i) => <circle key={i} cx={338 + i * 14} cy="296" r="2.6" fill={a.marquee_color} />)}
        <text x="500" y="329" textAnchor="middle" fontFamily='"Luckiest Guy", sans-serif' fontSize="22" fill={a.marquee_color}>{(a.marquee_text || `TONIGHT · ${ident.nickname || "HOCKEY"}`).toUpperCase()}</text>
      </g>
      {gates.map((g, i) => {
        const x = 150 + i * 190;
        return (
          <g key={i}>
            <path d={`M${x},420 L${x},372 Q${x + 50},340 ${x + 100},372 L${x + 100},420 Z`} fill="#ffe7a8" opacity=".85" stroke="#071233" strokeWidth="3" />
            <text x={x + 50} y="364" textAnchor="middle" fontSize="11" fontWeight="900" fontFamily="Nunito, sans-serif" fill="#fff">{g.toUpperCase()}</text>
          </g>
        );
      })}
      <rect x="0" y="420" width="1000" height="140" fill="#cfd6e6" />
      <rect x="0" y="420" width="1000" height="10" fill="#9aa3b5" />
      {a.statue_name ? (
        <g transform={`translate(${statueX} 470)`}>
          <rect x="-26" y="24" width="52" height="40" fill={{ granite: "#6b7280", bronze: "#7a5230", brick: "#8a3a2a" }[a.statue_base] || "#6b7280"} stroke="#071233" strokeWidth="2" />
          <path d={STATUE_D[a.statue_pose] || STATUE_D.cup} transform="translate(0 -18) scale(0.9)" fill="#5a4a2a" stroke="#2a2010" strokeWidth="2" />
          <text y="50" textAnchor="middle" fontSize="9" fontWeight="900" fontFamily="Nunito, sans-serif" fill="#fff">{a.statue_name.toUpperCase()}</text>
        </g>
      ) : null}
      {plaza.includes("screen") ? (
        <g><rect x="40" y="440" width="150" height="86" fill="#050914" stroke="#071233" strokeWidth="4" /><CrestInline crest={crest} logo={logo} x={115} y={483} size={60} id="fac-scr" /><rect x="110" y="526" width="10" height="34" fill="#39445e" /></g>
      ) : null}
      {plaza.includes("store") ? (
        <g><rect x="215" y="470" width="150" height="70" fill={c.primary} stroke="#071233" strokeWidth="3" /><rect x="225" y="490" width="130" height="44" fill="#ffe7a8" opacity=".8" /><text x="290" y="485" textAnchor="middle" fontSize="12" fontWeight="900" fontFamily="Nunito, sans-serif" fill="#fff">TEAM STORE</text></g>
      ) : null}
      {plaza.includes("rink") ? (
        <g><ellipse cx="640" cy="515" rx="110" ry="26" fill="#eaf6ff" stroke={c.secondary} strokeWidth="4" />{[0, 1, 2, 3, 4].map((i) => <circle key={i} cx={580 + i * 28} cy={510 + (i % 2) * 8} r="4" fill={i % 2 ? c.primary : "#071233"} />)}</g>
      ) : null}
      {plaza.includes("firepit") ? <g><ellipse cx="900" cy="530" rx="36" ry="9" fill="#39445e" /><path d="M885,528 Q900,490 915,528 Z" fill="#ff8a2a" filter="url(#as-glow)" /></g> : null}
      {plaza.includes("statue") && !a.statue_name ? <text x="820" y="500" textAnchor="middle" fontSize="11" fill="#071233" fontWeight="900">(name a statue under History)</text> : null}
    </svg>
  );
}

/** Inside: the home room (stalls, captain's corner, floor crest, motto) and the concourse wall of history. */
function InsideView({ a, ident, crest, logo, history, preview }) {
  const c = ident.colors || {};
  const caps = history?.captains || {};
  const capName = caps.captain?.name || "";
  const retired = Object.entries(history?.retired_numbers || {});
  const titles = (history?.summary?.championships || []).map(Number);
  const versions = (history?.versions || []).slice(-4);
  const seasonsStart = history?.first_season_in_save || new Date().getFullYear();
  const stalls = 22;
  return (
    <svg className="as-inside" viewBox="0 0 1000 620">
      <rect width="1000" height="620" fill="#0b1430" />
      <text x="20" y="34" className="as-inside__h">HOME DRESSING ROOM</text>
      <rect x="20" y="48" width="470" height="350" rx="14" fill="#2a2f45" stroke="#071233" strokeWidth="4" />
      <rect x="40" y="60" width="430" height="34" rx="6" fill={c.primary} />
      <text x="255" y="83" textAnchor="middle" fontFamily='"Luckiest Guy", sans-serif' fontSize="16" fill="#fff">{(a.motto || "Write a motto for the wall").toUpperCase()}</text>
      {Array.from({ length: stalls }).map((_, i) => {
        let x;
        let y;
        let rot = 0;
        if (i < 8) { x = 50 + i * 52; y = 104; } else if (i < 15) { x = 450; y = 150 + (i - 8) * 34; rot = 90; } else { x = 40; y = 150 + (i - 15) * 34; rot = -90; }
        const isCap = a.captain_corner && i === 0;
        return (
          <g key={i} transform={`translate(${x} ${y}) rotate(${rot})`}>
            <rect width="44" height="30" rx="3" fill={isCap ? c.secondary : a.stall_color} stroke="#071233" strokeWidth="2" />
            <text x="22" y="20" textAnchor="middle" fontSize="11" fontWeight="900" fontFamily="Nunito, sans-serif" fill="#fff">{isCap ? "C" : i + 2}</text>
          </g>
        );
      })}
      {a.captain_corner ? <text x="72" y="148" textAnchor="middle" fontSize="10" fontWeight="900" fill="#FFE23A" fontFamily="Nunito, sans-serif">{capName ? capName.split(" ").pop().toUpperCase() : "CAPTAIN"}</text> : null}
      {a.floor_crest ? <g><circle cx="255" cy="270" r="88" fill="#1d2338" /><CrestInline crest={crest} logo={logo} x={255} y={270} size={150} id="room-crest" /></g> : <text x="255" y="275" textAnchor="middle" fontSize="12" fill="#8a93ad">Tick "Crest on the floor" to put it on the carpet</text>}
      <text x="520" y="34" className="as-inside__h">CONCOURSE · HALL OF HONOUR</text>
      <rect x="510" y="48" width="470" height="350" rx="14" fill="#1a2244" stroke="#071233" strokeWidth="4" />
      {a.hall_of_honour ? (
        <g>
          {[
            ["Best season", history?.summary?.best_season ? `${history.summary.best_season.label} · ${history.summary.best_season.pts} pts` : "Still to come"],
            ["Most games", history?.summary?.most_games ? `${history.summary.most_games.name} · ${history.summary.most_games.gp} GP` : "Still to come"],
            ["Longest captain", history?.summary?.longest_captain ? `${history.summary.longest_captain.name}` : capName || "Still to come"],
            ["Retired numbers", retired.length ? retired.map(([n, r]) => `#${n} ${String(r.name || "").split(" ").pop()}`).join(" · ") : "None yet"],
          ].map(([h, v], i) => (
            <g key={h} transform={`translate(${530 + (i % 2) * 225} ${66 + Math.floor(i / 2) * 82})`}>
              <rect width="210" height="70" rx="8" fill="#fff7dc" stroke="#071233" strokeWidth="3" />
              <text x="12" y="24" fontFamily='"Luckiest Guy", sans-serif' fontSize="14" fill="#071233">{h.toUpperCase()}</text>
              <text x="12" y="50" fontSize="12" fontWeight="800" fontFamily="Nunito, sans-serif" fill="#071233">{String(v).slice(0, 30)}</text>
            </g>
          ))}
        </g>
      ) : <text x="745" y="150" textAnchor="middle" fontSize="12" fill="#8a93ad">Switch on the hall of honour under History</text>}
      {a.mural ? (
        <g>
          <rect x="525" y="240" width="440" height="148" rx="8" fill={c.primary} opacity=".9" />
          <line x1="540" y1="330" x2="950" y2="330" stroke="#fff" strokeWidth="3" />
          {[{ y: seasonsStart, l: "FIRST SEASON" }, ...titles.map((t) => ({ y: t, l: "CHAMPIONS" }))].slice(0, 6).map((m, i, arr) => {
            const x = 550 + (i * 390) / Math.max(1, arr.length - 1 || 1);
            return (
              <g key={`${m.y}-${i}`}>
                <circle cx={x} cy="330" r="7" fill={m.l === "CHAMPIONS" ? "#FFE23A" : "#fff"} />
                <text x={x} y="352" textAnchor="middle" fontSize="11" fontWeight="900" fontFamily="Nunito, sans-serif" fill="#fff">{m.y}</text>
                <text x={x} y="368" textAnchor="middle" fontSize="8" fontWeight="900" fontFamily="Nunito, sans-serif" fill="#fff">{m.l}</text>
              </g>
            );
          })}
          {versions.map((v, i) => (
            <g key={v.version} transform={`translate(${560 + i * 100} 246) scale(0.17)`}>
              <JerseyFlat u={v.identity?.uniforms?.home || ident.uniforms?.home} side="front" crest={null} logo={logo} preview={preview} uid={`mural-${v.version}`} />
            </g>
          ))}
        </g>
      ) : <text x="745" y="320" textAnchor="middle" fontSize="12" fill="#8a93ad">Switch on the timeline mural under History</text>}
      <text x="20" y="440" className="as-inside__h">NAMED SPACES</text>
      {[["West stand", a.stand_w], ["East stand", a.stand_e], ["Concourse", a.concourse], ["Lounge", a.lounge], ["Supporters", a.supporters_name], ...(a.gates || []).map((g, i) => [`Gate ${i + 1}`, g])].map(([k, v], i) => (
        <g key={k} transform={`translate(${20 + (i % 3) * 325} ${456 + Math.floor(i / 3) * 52})`}>
          <rect width="310" height="42" rx="8" fill={v ? "#fff7dc" : "#1a2244"} stroke="#071233" strokeWidth="3" />
          <text x="12" y="27" fontSize="12" fontWeight="900" fontFamily="Nunito, sans-serif" fill={v ? "#071233" : "#8a93ad"}>{`${k}: ${v || "unnamed"}`}</text>
        </g>
      ))}
    </svg>
  );
}

// ------------------------------------------------------------------ arena 3D (seat-by-seat building)
function useTextTexture(draw, deps, w = 256, h = 64) {
  return useCanvasTexture(draw, deps, w, h);
}

function SeatBlocks({ layout, colors }) {
  const ref = useRef();
  const n = layout.blocks.length;
  const geo = useMemo(() => new THREE.BoxGeometry(1, 1, 1), []);
  const invalidate = useThree((s) => s.invalidate);
  useEffect(() => {
    const m = ref.current;
    if (!m) return;
    const o = new THREE.Object3D();
    const col = new THREE.Color();
    layout.blocks.forEach((b, i) => {
      o.position.set(b.x + b.nx * b.dd * 0.5, b.y - b.h * 0.5, b.z + b.nz * b.dd * 0.5);
      o.rotation.set(0, Math.atan2(b.nx, b.nz), 0);
      o.scale.set(b.w, b.kind === "suite" ? b.h * 1.8 : b.h + 0.02, b.dd);
      o.updateMatrix();
      m.setMatrixAt(i, o.matrix);
      col.set(colors[i] || "#333");
      m.setColorAt(i, col);
    });
    m.instanceMatrix.needsUpdate = true;
    if (m.instanceColor) m.instanceColor.needsUpdate = true;
    m.computeBoundingSphere?.();
    invalidate();
  }, [layout, colors, invalidate]);
  return (
    <instancedMesh ref={ref} args={[geo, undefined, n]} key={n}>
      <meshStandardMaterial roughness={0.85} />
    </instancedMesh>
  );
}

function Crowd({ layout, colors, wave }) {
  const ref = useRef();
  const n = layout.blocks.length;
  const geo = useMemo(() => new THREE.BoxGeometry(1, 1, 1), []);
  const base = useMemo(() => layout.blocks.map((b) => [b.x + b.nx * b.dd * 0.62, b.y + 0.22, b.z + b.nz * b.dd * 0.62, Math.atan2(b.nx, b.nz)]), [layout]);
  const o = useMemo(() => new THREE.Object3D(), []);
  const place = (m, t) => {
    base.forEach(([x, y, z, ry], i) => {
      const on = !!colors[i];
      const bob = wave && on ? Math.max(0, Math.sin(t * 3 - Math.atan2(z, x) * 2)) * 0.35 : 0;
      o.position.set(x, y + bob, z);
      o.rotation.set(0, ry, 0);
      o.scale.setScalar(on ? 1 : 0.0001);
      o.scale.set(on ? 0.4 : 0.0001, on ? 0.46 : 0.0001, on ? 0.3 : 0.0001);
      o.updateMatrix();
      m.setMatrixAt(i, o.matrix);
    });
    m.instanceMatrix.needsUpdate = true;
  };
  const invalidate = useThree((s) => s.invalidate);
  useEffect(() => {
    const m = ref.current;
    if (!m) return;
    const col = new THREE.Color();
    colors.forEach((c, i) => { col.set(c || "#000"); m.setColorAt(i, col); });
    if (m.instanceColor) m.instanceColor.needsUpdate = true;
    place(m, 0);
    m.computeBoundingSphere?.();
    invalidate();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [base, colors]);
  useFrame((st) => {
    if (wave && ref.current) place(ref.current, st.clock.elapsedTime);
  });
  return (
    <instancedMesh ref={ref} args={[geo, undefined, n]} key={n} userData={{ noFloor: true }}>
      <meshStandardMaterial roughness={0.9} />
    </instancedMesh>
  );
}

/** A vertical band following the bowl at offset d (ribbon boards, fascia). */
function stripGeometry(d, y0, y1, curved, repeats = 6) {
  const rc = curved ? Math.min(RZ + d - 0.1, 4 + d * 0.95) : 0.6 + d * 0.08;
  const { pts } = rrPoints(RX + d, RZ + d, rc, 0.5);
  const all = [...pts, pts[0]];
  const pos = [];
  const uv = [];
  const idx = [];
  let acc = 0;
  const lens = [0];
  for (let i = 1; i < all.length; i += 1) { acc += Math.hypot(all[i].x - all[i - 1].x, all[i].z - all[i - 1].z); lens.push(acc); }
  all.forEach((p, i) => {
    pos.push(p.x, y0, p.z, p.x, y1, p.z);
    const u = (lens[i] / acc) * repeats;
    uv.push(u, 0, u, 1);
    if (i < all.length - 1) { const a = i * 2; idx.push(a, a + 2, a + 1, a + 1, a + 2, a + 3); }
  });
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
  g.setIndex(idx);
  g.computeVertexNormals();
  return g;
}

function Ribbon({ d, y0, y1, curved, text, color, glow = 1 }) {
  const geo = useMemo(() => stripGeometry(d, y0, y1, curved, 6), [d, y0, y1, curved]);
  useEffect(() => () => geo.dispose(), [geo]);
  const tex = useCanvasTexture((ctx, w, h) => {
    ctx.fillStyle = color || "#0B1430";
    ctx.fillRect(0, 0, w, h);
    ctx.fillStyle = "rgba(0,0,0,.35)";
    for (let x = 0; x < w; x += 4) ctx.fillRect(x, 0, 1, h);
    ctx.font = `900 ${h * 0.62}px "Luckiest Guy", Impact, sans-serif`;
    ctx.fillStyle = "#fff";
    ctx.textBaseline = "middle";
    ctx.textAlign = "center";
    ctx.fillText(String(text || "").toUpperCase(), w / 2, h * 0.54);
  }, [text, color], 1024, 64);
  useEffect(() => {
    tex.wrapS = THREE.RepeatWrapping;
    tex.needsUpdate = true;
  }, [tex]);
  return <mesh geometry={geo}><meshBasicMaterial map={tex} side={THREE.DoubleSide} toneMapped={false} color={new THREE.Color(glow, glow, glow)} /></mesh>;
}

function AdPanel({ ad, seg }) {
  const tex = useCanvasTexture((ctx, w, h) => {
    ctx.fillStyle = ad?.color || "#F4F6FB";
    ctx.fillRect(0, 0, w, h);
    ctx.font = `900 ${h * 0.5}px Nunito, sans-serif`;
    ctx.fillStyle = ad?.text || "#9aa3b5";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(String(ad?.name || "").toUpperCase(), w / 2, h / 2);
  }, [ad?.name, ad?.color, ad?.text], 512, 64);
  if (!ad || !ad.name) return null;
  const horiz = seg.side === "n" || seg.side === "s";
  const len = horiz ? seg.x1 - seg.x0 : seg.z1 - seg.z0;
  const pos = horiz ? [(seg.x0 + seg.x1) / 2, 0.3, seg.side === "n" ? -RZ + 0.03 : RZ - 0.03] : [seg.side === "w" ? -RX + 0.03 : RX - 0.03, 0.3, (seg.z0 + seg.z1) / 2];
  const ry = { n: 0, s: Math.PI, w: Math.PI / 2, e: -Math.PI / 2 }[seg.side];
  return <mesh position={pos} rotation={[0, ry, 0]}><planeGeometry args={[len * 0.98, 0.36]} /><meshStandardMaterial map={tex} roughness={0.6} /></mesh>;
}

function RinkV2({ a, colors, crestImg, iceImg, abbr, showCrest }) {
  const tex = useCanvasTexture((ctx, w, h) => {
    if (iceImg) {
      ctx.drawImage(iceImg, 0, 0, w, h);
    } else {
      drawRink(ctx, w, h, a, colors, crestImg, abbr, a.ice_logo === "none" ? "none" : "crest");
    }
    if (showCrest && crestImg && ["crest", "anniversary", "ring"].includes(a.ice_logo)) {
      const s = h * 0.36 * Number(a.ice_logo_scale || 1);
      ctx.drawImage(crestImg, w / 2 - s / 2, h / 2 - s / 2, s, s);
    }
  }, [iceImg, crestImg, a.ice_tint, a.center_line, a.ice_logo, a.ice_logo_scale, showCrest], 2048, 874);
  const iceGeo = useMemo(() => {
    const g = new THREE.ShapeGeometry(roundedRectShape(RINK_W, RINK_H, 4), 16);
    const pos = g.attributes.position;
    const uv = [];
    for (let i = 0; i < pos.count; i += 1) uv.push(pos.getX(i) / RINK_W + 0.5, pos.getY(i) / RINK_H + 0.5);
    g.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
    g.rotateX(-Math.PI / 2);
    return g;
  }, []);
  const boards = useMemo(() => ringGeometry(RINK_W + 0.5, RINK_H + 0.5, RINK_W, RINK_H, 4.2, 4, 0.55, false), []);
  const kick = useMemo(() => ringGeometry(RINK_W + 0.04, RINK_H + 0.04, RINK_W, RINK_H, 4.02, 4, 0.1, false), []);
  const trim = useMemo(() => ringGeometry(RINK_W + 0.56, RINK_H + 0.56, RINK_W - 0.04, RINK_H - 0.04, 4.2, 4, 0.12, false), []);
  const glass = useMemo(() => ringGeometry(RINK_W + 0.36, RINK_H + 0.36, RINK_W + 0.3, RINK_H + 0.3, 4.15, 4.12, 1.1, false), []);
  const posts = useMemo(() => (a.stanchion === "classic" ? rrPoints(RX + 0.33, RZ + 0.33, 4.15, 2.2).pts : []), [a.stanchion]);
  return (
    <group>
      <mesh geometry={iceGeo} position={[0, 0.01, 0]}><meshStandardMaterial map={tex} roughness={0.35 - Number(a.ice_sheen ?? 0.5) * 0.3} metalness={0.05} /></mesh>
      <mesh geometry={boards}><meshStandardMaterial color="#f4f6fb" roughness={0.6} /></mesh>
      <mesh geometry={kick}><meshStandardMaterial color={a.kick_color} roughness={0.6} /></mesh>
      <mesh geometry={trim} position={[0, 0.5, 0]}><meshStandardMaterial color={a.rail_color} roughness={0.5} /></mesh>
      <mesh geometry={glass} position={[0, 0.55, 0]}><meshStandardMaterial color={a.glass_tint} transparent opacity={0.18} roughness={0.05} /></mesh>
      {posts.map((p, i) => <mesh key={i} position={[p.x, 1.1, p.z]}><boxGeometry args={[0.12, 1.1, 0.12]} /><meshStandardMaterial color={a.pad_color} /></mesh>)}
      {boardSegments().map((sg, i) => <AdPanel key={i} seg={sg} ad={(a.board_ads || [])[i]} />)}
      {[-13.35, 13.35].map((x) => (
        <group key={x} position={[x, 0, 0]} rotation={[0, x < 0 ? 0 : Math.PI, 0]}>
          {[-0.45, 0.45].map((z) => <mesh key={z} position={[-0.0, 0.3, z]}><boxGeometry args={[0.06, 0.6, 0.06]} /><meshStandardMaterial color="#D3242C" /></mesh>)}
          <mesh position={[0, 0.6, 0]}><boxGeometry args={[0.06, 0.06, 0.96]} /><meshStandardMaterial color="#D3242C" /></mesh>
          <mesh position={[-0.3, 0.3, 0]}><boxGeometry args={[0.6, 0.6, 0.9]} /><meshStandardMaterial color="#ffffff" transparent opacity={0.25} /></mesh>
        </group>
      ))}
      {/* benches far side, penalty boxes camera side */}
      {[[-3.2, 4], [3.2, 4]].map(([x, len]) => (
        <group key={x} position={[x, 0, -RZ - 1.0]}>
          <mesh position={[0, 0.35, 0.3]}><boxGeometry args={[len, 0.7, 0.12]} /><meshStandardMaterial color={a.bench_color} /></mesh>
          <mesh position={[0, 0.3, -0.25]}><boxGeometry args={[len, 0.25, 0.5]} /><meshStandardMaterial color={a.bench_seat} /></mesh>
        </group>
      ))}
      {[[-1.3, 1.8], [1.3, 1.8]].map(([x, len]) => <mesh key={x} position={[x, 0.35, RZ + 0.9]}><boxGeometry args={[len, 0.7, 0.9]} /><meshStandardMaterial color="#2A3350" /></mesh>)}
    </group>
  );
}

function GoalLights({ a, flash }) {
  const ref = useRef();
  useFrame((st) => {
    if (ref.current) ref.current.rotation.y = flash ? st.clock.elapsedTime * 8 : 0;
  });
  const on = flash ? 3 : 0.4;
  return [-1, 1].map((s) => (
    <group key={s} position={[s * (RX + 0.6), 1.9, 0]}>
      {a.goal_light === "lamp" ? <mesh><boxGeometry args={[0.4, 0.4, 0.5]} /><meshStandardMaterial color={a.goal_light_color} emissive={a.goal_light_color} emissiveIntensity={on} /></mesh> : null}
      {a.goal_light === "halo" ? <mesh rotation={[Math.PI / 2, 0, 0]}><torusGeometry args={[0.35, 0.07, 8, 24]} /><meshStandardMaterial color={a.goal_light_color} emissive={a.goal_light_color} emissiveIntensity={on} /></mesh> : null}
      {a.goal_light === "beacon" || !a.goal_light ? (
        <group ref={s < 0 ? ref : undefined}>
          <mesh><cylinderGeometry args={[0.2, 0.24, 0.45, 16]} /><meshStandardMaterial color={a.goal_light_color} emissive={a.goal_light_color} emissiveIntensity={on} transparent opacity={0.9} /></mesh>
          <mesh position={[0.18, 0, 0]}><boxGeometry args={[0.05, 0.3, 0.2]} /><meshStandardMaterial color="#fff" /></mesh>
        </group>
      ) : null}
      {flash ? <pointLight color={a.goal_light_color} intensity={40} distance={14} /> : null}
    </group>
  ));
}

function ScoreboardV2({ a, ident, y, state }) {
  const tex = useCanvasTexture((ctx, w, h) => drawScoreFace(ctx, w, h, { a, ident, state }),
    [a.board_face, a.board, ident.colors?.primary, ident.abbreviation, JSON.stringify(state)], 512, 288);
  const ref = useRef();
  useFrame((_, dt) => {
    if (ref.current && a.board === "cube") ref.current.rotation.y += dt * 0.15;
  });
  if (a.board === "none") return null;
  if (a.board === "curved") {
    return (
      <group position={[0, y, 0]}>
        <mesh><cylinderGeometry args={[3.2, 3.2, 2.2, 48, 1, true]} /><meshBasicMaterial map={tex} side={THREE.DoubleSide} toneMapped={false} /></mesh>
        <mesh position={[0, 1.2, 0]}><cylinderGeometry args={[3.3, 3.3, 0.2, 48]} /><meshStandardMaterial color={a.board_frame} /></mesh>
        <mesh position={[0, -1.25, 0]}><torusGeometry args={[3.1, 0.12, 8, 48]} /><meshBasicMaterial color={a.board_ring} toneMapped={false} /></mesh>
      </group>
    );
  }
  if (a.board === "vintage") {
    return (
      <group position={[0, y, 0]}>
        <mesh><boxGeometry args={[2.6, 1.6, 2.6]} /><meshStandardMaterial color={a.board_frame} /></mesh>
        {[0, 1, 2, 3].map((i) => (
          <group key={i} rotation={[0, (i * Math.PI) / 2, 0]}>
            <mesh position={[0, 0, 1.31]}><planeGeometry args={[2.4, 1.35]} /><meshBasicMaterial map={tex} toneMapped={false} /></mesh>
            <mesh position={[0, 1.1, 1.3]} rotation={[0, 0, 0]}><circleGeometry args={[0.38, 24]} /><meshBasicMaterial color="#f4ecd2" toneMapped={false} /></mesh>
          </group>
        ))}
        <mesh position={[0, 1.1, 0]}><boxGeometry args={[2.2, 0.8, 2.2]} /><meshStandardMaterial color={a.board_frame} /></mesh>
        <mesh position={[0, -0.9, 0]}><cylinderGeometry args={[1.5, 1.5, 0.15, 32]} /><meshBasicMaterial color={a.board_ring} toneMapped={false} /></mesh>
      </group>
    );
  }
  return (
    <group ref={ref} position={[0, y, 0]}>
      <mesh><boxGeometry args={[4.6, 2.9, 4.6]} /><meshStandardMaterial color={a.board_frame} /></mesh>
      {[0, 1, 2, 3].map((i) => (
        <mesh key={i} rotation={[0, (i * Math.PI) / 2, 0]} position={[Math.sin((i * Math.PI) / 2) * 2.31, 0, Math.cos((i * Math.PI) / 2) * 2.31]}>
          <planeGeometry args={[4.3, 2.6]} />
          <meshBasicMaterial map={tex} toneMapped={false} />
        </mesh>
      ))}
      <mesh position={[0, -1.6, 0]}><cylinderGeometry args={[2.6, 2.6, 0.3, 32]} /><meshBasicMaterial color={a.board_ring} toneMapped={false} /></mesh>
    </group>
  );
}

function RoofV2({ a, roofY, span }) {
  const beams = Math.max(3, Math.round((2 * span) / Number(a.beam_spacing || 6)));
  if (a.roof === "open") return null;
  if (a.roof === "timber") {
    return (
      <group>
        {Array.from({ length: beams }).map((_, i) => (
          <mesh key={i} position={[-span + (i + 0.5) * ((2 * span) / beams), roofY - 6, 0]} rotation={[0, Math.PI / 2, 0]}>
            <torusGeometry args={[span * 0.62, 0.3, 6, 32, Math.PI]} />
            <meshStandardMaterial color={a.beam_color} roughness={0.9} emissive={a.beam_color} emissiveIntensity={Number(a.light_rafters ?? 35) / 300} />
          </mesh>
        ))}
        <mesh position={[0, roofY + span * 0.62 - 6.2, 0]} rotation={[-Math.PI / 2, 0, 0]}><planeGeometry args={[2.4 * span, 1.6 * span]} /><meshStandardMaterial color="#2a1f1a" side={THREE.DoubleSide} /></mesh>
      </group>
    );
  }
  if (a.roof === "industrial") {
    return (
      <group position={[0, roofY - 2, 0]}>
        <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, 0.6, 0]}><planeGeometry args={[2.4 * span, 1.8 * span]} /><meshStandardMaterial color="#1a1f2b" side={THREE.DoubleSide} /></mesh>
        {Array.from({ length: beams }).map((_, i) => <mesh key={i} position={[-span + (i + 0.5) * ((2 * span) / beams), 0, 0]}><boxGeometry args={[0.35, 0.5, 1.6 * span]} /><meshStandardMaterial color={a.beam_color} /></mesh>)}
        {[-4, 4].map((z) => <mesh key={z} position={[0, -0.3, z]} rotation={[0, 0, Math.PI / 2]}><cylinderGeometry args={[0.45, 0.45, 2 * span, 16]} /><meshStandardMaterial color="#8a93ad" metalness={0.6} /></mesh>)}
      </group>
    );
  }
  if (a.roof === "truss") {
    return (
      <group position={[0, roofY, 0]}>
        {Array.from({ length: beams }).map((_, i) => (
          <group key={i} position={[-span + (i + 0.5) * ((2 * span) / beams), 0, 0]}>
            <mesh><boxGeometry args={[0.25, 0.25, 1.7 * span]} /><meshStandardMaterial color={a.beam_color} emissive={a.beam_color} emissiveIntensity={Number(a.light_rafters ?? 35) / 300} /></mesh>
            <mesh position={[0, -1, 0]}><boxGeometry args={[0.2, 0.2, 1.7 * span]} /><meshStandardMaterial color={a.beam_color} /></mesh>
            {Array.from({ length: 9 }).map((__, j) => <mesh key={j} position={[0, -0.5, -0.8 * span + (j * 1.6 * span) / 8]} rotation={[j % 2 ? 0.7 : -0.7, 0, 0]}><boxGeometry args={[0.12, 1.3, 0.12]} /><meshStandardMaterial color={a.beam_color} /></mesh>)}
          </group>
        ))}
        <mesh position={[0, 0.8, 0]} rotation={[-Math.PI / 2, 0, 0]}><planeGeometry args={[2.4 * span, 1.8 * span]} /><meshStandardMaterial color="#0b1430" side={THREE.DoubleSide} /></mesh>
      </group>
    );
  }
  return (
    <group>
      <mesh position={[0, roofY - 6, 0]} scale={[1.45 * span / 24, 0.5, 1.1 * span / 24]}>
        <sphereGeometry args={[24, 40, 16, 0, Math.PI * 2, 0, Math.PI / 2]} />
        <meshStandardMaterial color="#0b1430" side={THREE.BackSide} roughness={1} />
      </mesh>
      <mesh position={[0, roofY - 0.5, 0]} rotation={[Math.PI / 2, 0, 0]}><torusGeometry args={[span * 0.45, 0.15, 6, 64]} /><meshBasicMaterial color="#cfe0ff" toneMapped={false} /></mesh>
    </group>
  );
}

function BannerMesh({ draw, deps, pos, size, shape = "classic", ry = 0 }) {
  const tex = useCanvasTexture((ctx, w, h) => {
    ctx.clearRect(0, 0, w, h);
    ctx.save();
    ctx.beginPath();
    if (shape === "pennant") { ctx.moveTo(0, 0); ctx.lineTo(w, 0); ctx.lineTo(w / 2, h); ctx.closePath(); } else ctx.rect(0, 0, w, h);
    ctx.clip();
    draw(ctx, w, h);
    ctx.restore();
  }, deps, 128, 200);
  return <mesh position={pos} rotation={[0, ry, 0]}><planeGeometry args={size} /><meshStandardMaterial map={tex} transparent side={THREE.DoubleSide} alphaTest={0.05} /></mesh>;
}

function RafterBanners({ a, ident, titles, retired, crestImg, y, ev }) {
  const style = a.banner_style || "classic";
  const size = style === "modern" ? [1.3, 3.6] : [2, 3.1];
  const c = ident.colors || {};
  const ts = titles.slice(-8);
  const rs = retired.slice(0, 8);
  const flags = ev?.kind === "tournament" ? (ev.flags.length ? ev.flags : ["CAN", "USA", "SWE", "FIN", "CZE", "SUI"]) : [];
  const flagCols = [["#D52B1E", "#FFFFFF"], ["#0A3161", "#B31942"], ["#006AA7", "#FECC02"], ["#FFFFFF", "#002F6C"], ["#11457E", "#D7141A"], ["#DA291C", "#FFFFFF"]];
  return (
    <group>
      {(ts.length ? ts : [null]).map((t, i) => (
        <BannerMesh key={`t${i}`} shape={style} pos={[-RX - 2, y, (i - (Math.max(1, ts.length) - 1) / 2) * (size[0] + 0.5)]} size={size} ry={Math.PI / 2}
          deps={[t, a.banner_color, a.banner_text_color, crestImg, style]}
          draw={(ctx, w, h) => {
            ctx.fillStyle = a.banner_color;
            ctx.fillRect(0, 0, w, h);
            if (crestImg) ctx.drawImage(crestImg, w * 0.18, h * 0.08, w * 0.64, w * 0.64);
            ctx.fillStyle = a.banner_text_color;
            ctx.textAlign = "center";
            ctx.font = `900 ${w * 0.15}px "Luckiest Guy", sans-serif`;
            ctx.fillText(t ? "CHAMPIONS" : "WAITING", w / 2, h * 0.62);
            ctx.font = `900 ${w * 0.26}px "Luckiest Guy", sans-serif`;
            ctx.fillText(t ? String(t) : "· · ·", w / 2, h * 0.82);
          }} />
      ))}
      {rs.map(([num, r], i) => (a.retired_display === "wall" ? (
        <BannerMesh key={`r${i}`} pos={[RX + 2.2 + 0.1, a._wallY || y - 4, (i - (rs.length - 1) / 2) * 1.7]} size={[1.4, 1.4]} ry={-Math.PI / 2}
          deps={[num, r.name, c.primary]} draw={(ctx, w, h) => {
            ctx.fillStyle = "#0b1022"; ctx.fillRect(0, 0, w, h);
            ctx.strokeStyle = c.secondary; ctx.lineWidth = 8; ctx.strokeRect(4, 4, w - 8, h - 8);
            ctx.fillStyle = "#fff"; ctx.textAlign = "center"; ctx.font = `900 ${w * 0.45}px "Luckiest Guy", sans-serif`; ctx.fillText(String(num), w / 2, h * 0.55);
            ctx.font = `900 ${w * 0.1}px Nunito, sans-serif`; ctx.fillText(String(r.name || "").split(" ").pop().toUpperCase(), w / 2, h * 0.8);
          }} />
      ) : (
        <BannerMesh key={`r${i}`} pos={[RX + 2, y, (i - (rs.length - 1) / 2) * (size[0] + 0.5)]} size={size} ry={-Math.PI / 2} shape={a.retired_display === "sweater" ? "classic" : style}
          deps={[num, r.name, a.retired_display, c.primary, a.banner_color]} draw={(ctx, w, h) => {
            if (a.retired_display === "sweater") {
              ctx.fillStyle = c.primary;
              ctx.beginPath(); ctx.moveTo(w * 0.3, 0); ctx.lineTo(w * 0.7, 0); ctx.lineTo(w, h * 0.18); ctx.lineTo(w * 0.86, h * 0.34); ctx.lineTo(w * 0.78, h * 0.3); ctx.lineTo(w * 0.78, h); ctx.lineTo(w * 0.22, h); ctx.lineTo(w * 0.22, h * 0.3); ctx.lineTo(w * 0.14, h * 0.34); ctx.lineTo(0, h * 0.18); ctx.closePath(); ctx.fill();
              ctx.fillStyle = c.secondary; ctx.fillRect(w * 0.22, h * 0.8, w * 0.56, h * 0.06);
            } else { ctx.fillStyle = a.banner_color; ctx.fillRect(0, 0, w, h); }
            ctx.fillStyle = a.retired_display === "sweater" ? "#fff" : a.banner_text_color; ctx.textAlign = "center";
            ctx.font = `900 ${w * 0.1}px Nunito, sans-serif`; ctx.fillText(String(r.name || "").split(" ").pop().toUpperCase(), w / 2, h * 0.25);
            ctx.font = `900 ${w * 0.42}px "Luckiest Guy", sans-serif`; ctx.fillText(String(num), w / 2, h * 0.62);
          }} />
      )))}
      {flags.map((f, i) => (
        <BannerMesh key={`f${i}`} pos={[(i - (flags.length - 1) / 2) * 2.6, y + 1, 0]} size={[2.2, 1.4]} deps={[f, i]}
          draw={(ctx, w, h) => { const [p, q] = flagCols[i % flagCols.length]; ctx.fillStyle = p; ctx.fillRect(0, 0, w, h); ctx.fillStyle = q; ctx.fillRect(0, h * 0.36, w, h * 0.28); ctx.fillStyle = "#071233"; ctx.textAlign = "center"; ctx.font = `900 ${h * 0.2}px Nunito, sans-serif`; ctx.fillText(String(f).toUpperCase(), w / 2, h * 0.56); }} />
      ))}
    </group>
  );
}

function SupportersKit({ a, layout }) {
  const spot = a.supporters_spot;
  const flagSpot = a.flags_spot;
  const front = layout.fp.gap + 0.1;
  const place = (s, d, y) => ({ w: [[-RX - d, y, 0], Math.PI / 2], e: [[RX + d, y, 0], -Math.PI / 2], n: [[0, y, -RZ - d], 0], s: [[0, y, RZ + d], Math.PI] }[s]);
  const ref = useRef();
  useFrame((st) => {
    if (ref.current) ref.current.children.forEach((m, i) => { m.rotation.z = Math.sin(st.clock.elapsedTime * 2.4 + i) * 0.25; });
  });
  const midRow = layout.fp.gap + layout.L * layout.fp.depth * 0.5;
  const midY = 0.65 + layout.L * layout.fp.rise * 0.6;
  return (
    <group>
      {spot !== "none" && place(spot, front, 1.05) ? (
        <BannerMesh pos={place(spot, front, 1.05)[0]} ry={place(spot, front, 1.05)[1]} size={spot === "n" || spot === "s" ? [10, 0.9] : [8, 0.9]}
          deps={[a.supporters_banner, a.supporters_name, a.supporters_color]} draw={(ctx, w, h) => {
            ctx.fillStyle = a.supporters_color; ctx.fillRect(0, 0, w, h); ctx.fillStyle = "#fff"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
            ctx.font = `900 ${h * 0.1}px "Luckiest Guy", sans-serif`; ctx.save(); ctx.scale(1, 1); ctx.fillText((a.supporters_banner || a.supporters_name || "OUR HOUSE").toUpperCase(), w / 2, h / 2); ctx.restore();
          }} />
      ) : null}
      {flagSpot !== "none" && place(flagSpot, midRow, midY + 1.6) ? (
        <group ref={ref}>
          {[-3, -1, 1, 3].map((o, i) => {
            const [p, ry] = place(flagSpot, midRow, midY + 1.6);
            const along = flagSpot === "n" || flagSpot === "s" ? [o * 1.6, 0, 0] : [0, 0, o * 1.2];
            return <mesh key={i} position={[p[0] + along[0], p[1], p[2] + along[2]]} rotation={[0, ry, 0]}><planeGeometry args={[1.2, 0.8]} /><meshStandardMaterial color={i % 2 ? a.supporters_color : "#ffffff"} side={THREE.DoubleSide} /></mesh>;
          })}
        </group>
      ) : null}
    </group>
  );
}

const TUNNEL_POS = { nw: [-RX - 0.6, -RZ - 0.6, Math.PI * 0.25], ne: [RX + 0.6, -RZ - 0.6, -Math.PI * 0.25], sw: [-RX - 0.6, RZ + 0.6, Math.PI * 0.75], se: [RX + 0.6, RZ + 0.6, -Math.PI * 0.75], n: [0, -RZ - 1.6, 0], s: [0, RZ + 1.6, Math.PI] };

function Tunnel({ spot, a, home, lit }) {
  const p = TUNNEL_POS[spot] || TUNNEL_POS.sw;
  const style = home ? a.tunnel_style : "plain";
  const col = home ? a.tunnel_color : "#39445e";
  return (
    <group position={[p[0], 0, p[1]]} rotation={[0, p[2], 0]}>
      <mesh position={[0, 1.3, 0]}><boxGeometry args={[2.4, 0.4, 0.5]} /><meshStandardMaterial color={col} /></mesh>
      {[-1.05, 1.05].map((x) => <mesh key={x} position={[x, 0.6, 0]}><boxGeometry args={[0.3, 1.2, 0.5]} /><meshStandardMaterial color={col} /></mesh>)}
      {style === "arch" ? <mesh position={[0, 1.45, 0]}><torusGeometry args={[1.05, 0.16, 8, 24, Math.PI]} /><meshStandardMaterial color={col} /></mesh> : null}
      {style === "fortress" ? [-1, -0.33, 0.33, 1].map((x) => <mesh key={x} position={[x, 1.65, 0]}><boxGeometry args={[0.35, 0.35, 0.5]} /><meshStandardMaterial color={col} /></mesh>) : null}
      {style === "retired" ? <mesh position={[0, 1.95, 0]}><boxGeometry args={[2.4, 0.8, 0.2]} /><meshStandardMaterial color="#0b1022" emissive={a.banner_color} emissiveIntensity={0.35} /></mesh> : null}
      <mesh position={[0, 0.6, -0.3]}><planeGeometry args={[1.8, 1.2]} /><meshBasicMaterial color={lit ? "#fff6d0" : "#050914"} toneMapped={false} /></mesh>
      {lit ? <pointLight position={[0, 1, 0.8]} intensity={25} distance={10} color="#fff3d0" /> : null}
    </group>
  );
}

function SignatureFeature({ a, layout, roofY }) {
  const back = layout.outer - 0.6;
  const brick = useCanvasTexture((ctx, w, h) => {
    ctx.fillStyle = "#7a2e22"; ctx.fillRect(0, 0, w, h); ctx.strokeStyle = "#4a1a12"; ctx.lineWidth = 2;
    for (let y = 0; y < h; y += 16) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke(); for (let x = (y / 16) % 2 ? 16 : 0; x < w; x += 32) { ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x, y + 16); ctx.stroke(); } }
  }, [], 256, 256);
  const sky = useCanvasTexture((ctx, w, h) => {
    const g = ctx.createLinearGradient(0, 0, 0, h); g.addColorStop(0, "#081030"); g.addColorStop(1, "#24407a"); ctx.fillStyle = g; ctx.fillRect(0, 0, w, h);
    for (let i = 0; i < 18; i += 1) { const bw = 10 + hash01(i) * 18; const bh = 30 + hash01(i + 9) * 90; const x = i * 14; ctx.fillStyle = "#0b1022"; ctx.fillRect(x, h - bh, bw, bh); ctx.fillStyle = "#ffd27a"; for (let k = 0; k < 6; k += 1) ctx.fillRect(x + 3 + (k % 2) * 6, h - bh + 8 + k * 12, 3, 4); }
  }, [], 256, 256);
  const neon = useCanvasTexture((ctx, w, h) => {
    ctx.clearRect(0, 0, w, h); ctx.shadowColor = a.marquee_color; ctx.shadowBlur = 18; ctx.fillStyle = a.marquee_color; ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.font = `900 ${h * 0.5}px "Luckiest Guy", sans-serif`; ctx.fillText(String(a.name || "").toUpperCase(), w / 2, h / 2);
  }, [a.name, a.marquee_color], 1024, 128);
  const clock = useCanvasTexture((ctx, w, h) => {
    ctx.fillStyle = "#f4ecd2"; ctx.beginPath(); ctx.arc(w / 2, h / 2, w / 2 - 4, 0, Math.PI * 2); ctx.fill(); ctx.strokeStyle = "#2a2010"; ctx.lineWidth = 8; ctx.stroke();
    for (let i = 0; i < 12; i += 1) { const t = (i / 12) * Math.PI * 2; ctx.fillStyle = "#2a2010"; ctx.fillRect(w / 2 + Math.cos(t) * w * 0.38 - 4, h / 2 + Math.sin(t) * h * 0.38 - 4, 8, 8); }
    ctx.lineWidth = 10; ctx.beginPath(); ctx.moveTo(w / 2, h / 2); ctx.lineTo(w / 2, h * 0.2); ctx.moveTo(w / 2, h / 2); ctx.lineTo(w * 0.72, h / 2); ctx.stroke();
  }, [], 256, 256);
  if (a.signature === "brick") {
    return <mesh position={[-RX - back, roofY / 2, 0]} rotation={[0, Math.PI / 2, 0]}><planeGeometry args={[2 * (RZ + back), roofY]} /><meshStandardMaterial map={brick} /></mesh>;
  }
  if (a.signature === "windows") {
    return [[-1, -1], [1, -1], [-1, 1], [1, 1]].map(([sx, sz]) => (
      <mesh key={`${sx}${sz}`} position={[sx * (RX + back * 0.72), roofY * 0.55, sz * (RZ + back * 0.72)]} rotation={[0, Math.atan2(-sx, -sz), 0]}>
        <planeGeometry args={[8, roofY * 0.7]} /><meshBasicMaterial map={sky} toneMapped={false} />
      </mesh>
    ));
  }
  if (a.signature === "clock") {
    return (
      <group position={[RX + back * 0.6, roofY * 0.62, 0]}>
        <mesh><cylinderGeometry args={[1.4, 1.4, 0.5, 32]} /><meshStandardMaterial color="#5a4a2a" metalness={0.4} /></mesh>
        <mesh position={[-0.27, 0, 0]} rotation={[0, -Math.PI / 2, 0]}><circleGeometry args={[1.3, 32]} /><meshBasicMaterial map={clock} toneMapped={false} /></mesh>
      </group>
    );
  }
  if (a.signature === "neon") {
    return <mesh position={[-RX - back * 0.7, roofY * 0.66, 0]} rotation={[0, Math.PI / 2, 0]}><planeGeometry args={[16, 2]} /><meshBasicMaterial map={neon} transparent toneMapped={false} /></mesh>;
  }
  return null;
}

function Resurfacer({ a }) {
  const tex = useCanvasTexture((ctx, w, h) => {
    ctx.fillStyle = a.zamboni_color; ctx.fillRect(0, 0, w, h); ctx.fillStyle = "#071233"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.font = `900 ${h * 0.32}px "Luckiest Guy", sans-serif`; ctx.fillText(String(a.zamboni_sponsor || "").toUpperCase(), w / 2, h / 2);
  }, [a.zamboni_color, a.zamboni_sponsor], 256, 96);
  return (
    <group position={[9, 0, 2]}>
      <mesh position={[0, 0.55, 0]}><boxGeometry args={[2.4, 0.9, 1.3]} /><meshStandardMaterial color={a.zamboni_color} /></mesh>
      <mesh position={[0, 0.6, 0.66]}><planeGeometry args={[2.2, 0.7]} /><meshStandardMaterial map={tex} /></mesh>
      <mesh position={[0.6, 1.25, 0]}><boxGeometry args={[0.9, 0.5, 1.1]} /><meshStandardMaterial color="#cfe8ff" transparent opacity={0.5} /></mesh>
    </group>
  );
}

function Projection({ kind, crestImg, t, a, history }) {
  const tex = useCanvasTexture((ctx, w, h) => {
    ctx.clearRect(0, 0, w, h);
    if (kind === "crest" && crestImg) ctx.drawImage(crestImg, w * 0.1, h * 0.1, w * 0.8, h * 0.8);
    if (kind === "history") {
      ctx.fillStyle = "#fff"; ctx.textAlign = "center"; ctx.font = `900 ${h * 0.12}px "Luckiest Guy", sans-serif`;
      ctx.fillText(`SINCE ${history?.first_season_in_save || ""}`, w / 2, h * 0.4);
      ctx.fillText(`${(history?.summary?.championships || []).length} TITLES`, w / 2, h * 0.6);
    }
  }, [kind, crestImg], 512, 512);
  if (kind === "none") return null;
  if (kind === "path") {
    const p = TUNNEL_POS[a.tunnel_home] || TUNNEL_POS.sw;
    const len = Math.hypot(p[0], p[1]);
    return <mesh position={[p[0] / 2, 0.04, p[1] / 2]} rotation={[-Math.PI / 2, 0, -Math.atan2(p[1], p[0])]}><planeGeometry args={[len * Math.min(1, t), 1.2]} /><meshBasicMaterial color="#9fd0ff" transparent opacity={0.7} toneMapped={false} /></mesh>;
  }
  const s = 4 + Math.min(1, t) * 8;
  return <mesh position={[0, 0.05, 0]} rotation={[-Math.PI / 2, 0, 0]}><planeGeometry args={[s, s]} /><meshBasicMaterial map={tex} transparent opacity={0.85} toneMapped={false} /></mesh>;
}

function CameraRig({ preset, a, layout }) {
  const camera = useThree((s) => s.camera);
  const controls = useThree((s) => s.controls);
  useEffect(() => {
    const h = Number(a.cam_height ?? 0.5);
    const ang = Number(a.cam_angle ?? 0.5);
    const sp = a.supporters_spot && a.supporters_spot !== "none" ? a.supporters_spot : "w";
    const midD = layout.fp.gap + layout.L * layout.fp.depth * 0.5;
    const midY = 0.65 + layout.L * layout.fp.rise * 0.5 + 1;
    const P = {
      broadcast: [[0, 7 + h * 16, 16 + layout.outer * 0.6 + ang * 10], [0, 0, 0]],
      overhead: [[0, 52 + layout.outer, 0.1], [0, 0, 0]],
      ice: [[-7, 1.1, 5], [9, 1, -1]],
      net: [[-RX - 2.5, 3.2, 0], [4, 0.5, 0]],
      balcony: [[0, Math.max(2, layout.upperY - 1.6), RZ + layout.fp.gap + (layout.L - 2) * layout.fp.depth], [0, 1, 0]],
      supporters: [{ w: [-RX - midD, midY, 0], e: [RX + midD, midY, 0], n: [0, midY, -RZ - midD], s: [0, midY, RZ + midD] }[sp], [0, 0, 0]],
      rafters: [[0, layout.top + 6, 6], [0, 0, 0]],
      fan: [[RX * 0.4, 0.65 + layout.L * layout.fp.rise * 0.8 + 1, RZ + layout.fp.gap + layout.L * layout.fp.depth * 0.8], [0, 0, 0]],
    }[preset] || null;
    if (!P) return;
    camera.position.set(...P[0]);
    if (controls) {
      controls.target.set(...P[1]);
      controls.update();
    } else camera.lookAt(...P[1]);
  }, [preset, camera, controls, a.cam_height, a.cam_angle, a.supporters_spot, layout]);
  return null;
}

// ------------------------------------------------------------------ 3D builder tools
// Click-to-edit with a highlight box, free-placed props with a ghost preview, grid / angle snap /
// axis lock while moving, and a first-person walk-through. 1 scene unit ≈ 2 m (the rink is 30 long).
const UNIT_FT = 6.67;
export const PROP_KINDS = [
  ["statue", "Statue"], ["flag", "Flag pole"], ["sign", "Sign"], ["banner_stand", "Banner stand"], ["trophy", "Trophy plinth"],
  ["speaker", "Speaker stack"], ["drum", "Supporters' drum"], ["spotlight", "Spotlight"], ["cannon", "T-shirt cannon"],
  ["stage", "Stage"], ["camera", "TV camera"], ["plant", "Planter"],
];
const PROP_LABEL = Object.fromEntries(PROP_KINDS);
const DragCtx = React.createContext(null);

function inProp(obj, id) {
  for (let o = obj; o; o = o.parent) {
    if (o.userData && o.userData.propId != null) return id == null || o.userData.propId === id;
  }
  return false;
}

/** Wraps a part of the building: click picks it (yellow box), hover shows a light box. */
function Pick({ id, tools, children, noBox = false }) {
  const ref = useRef();
  const [hover, setHover] = useState(false);
  const [box, setBox] = useState(null);
  const on = !!tools && !noBox && (tools.sel === id || hover);
  useEffect(() => {
    if (!on || !ref.current) { setBox(null); return; }
    const b = new THREE.Box3().setFromObject(ref.current);
    if (b.isEmpty()) return;
    const s = new THREE.Vector3();
    const c = new THREE.Vector3();
    b.getSize(s);
    b.getCenter(c);
    setBox({ s: s.toArray().map((v) => Math.max(0.2, v + 0.3)), c: c.toArray() });
  }, [on, tools?.selVersion]); // eslint-disable-line react-hooks/exhaustive-deps
  const edges = useMemo(() => (box ? new THREE.EdgesGeometry(new THREE.BoxGeometry(...box.s)) : null), [box]);
  useEffect(() => () => edges?.dispose(), [edges]);
  if (!tools) return children;
  return (
    <>
      <group ref={ref}
        onClick={(e) => { if (tools.placeKind || e.delta > 5) return; e.stopPropagation(); tools.onPick(id, e); }}
        onPointerOver={(e) => { if (tools.placeKind) return; e.stopPropagation(); setHover(true); }}
        onPointerOut={() => setHover(false)}>
        {children}
      </group>
      {edges ? (
        <lineSegments position={box.c} geometry={edges} renderOrder={10} raycast={() => null}>
          <lineBasicMaterial color={tools.sel === id ? "#ffe23a" : "#7fd3ff"} depthTest={false} transparent opacity={0.9} />
        </lineSegments>
      ) : null}
    </>
  );
}

/** One placed prop, built from primitives so it costs almost nothing to draw. */
function ArenaProp({ p, ghost = false, selected = false }) {
  const col = p.color || "#1E3A8A";
  const rc = ghost ? { raycast: () => null } : {};
  const M = ({ c = col, rough = 0.6, metal = 0, emissive }) => (
    <meshStandardMaterial color={c} roughness={rough} metalness={metal} emissive={emissive || "#000000"} transparent={ghost} opacity={ghost ? 0.45 : 1} />
  );
  const label = String(p.text || "").toUpperCase();
  let body = null;
  switch (p.kind) {
    case "statue":
      body = (<>
        <mesh {...rc} position={[0, 0.3, 0]}><boxGeometry args={[0.9, 0.6, 0.9]} /><M c="#8d8a84" rough={0.9} /></mesh>
        <mesh {...rc} position={[0, 0.95, 0]}><cylinderGeometry args={[0.18, 0.24, 0.7, 10]} /><M c="#a8743a" metal={0.6} rough={0.35} /></mesh>
        <mesh {...rc} position={[0, 1.42, 0]}><sphereGeometry args={[0.15, 12, 10]} /><M c="#a8743a" metal={0.6} rough={0.35} /></mesh>
        <mesh {...rc} position={[0.26, 1.2, 0]} rotation={[0, 0, -0.9]}><cylinderGeometry args={[0.03, 0.03, 0.8, 6]} /><M c="#a8743a" metal={0.6} rough={0.35} /></mesh>
      </>);
      break;
    case "flag":
      body = (<>
        <mesh {...rc} position={[0, 1.6, 0]}><cylinderGeometry args={[0.03, 0.04, 3.2, 8]} /><M c="#d9dde5" metal={0.7} rough={0.3} /></mesh>
        <mesh {...rc} position={[0.55, 2.8, 0]}><boxGeometry args={[1.1, 0.7, 0.02]} /><M /></mesh>
      </>);
      break;
    case "sign":
      body = (<>
        {[-0.8, 0.8].map((x) => <mesh {...rc} key={x} position={[x, 0.5, 0]}><boxGeometry args={[0.08, 1, 0.08]} /><M c="#2b2f3a" /></mesh>)}
        <mesh {...rc} position={[0, 1.25, 0]}><boxGeometry args={[2, 0.8, 0.08]} /><M /></mesh>
        {label && !ghost ? <BannerMesh pos={[0, 1.25, 0.05]} size={[1.9, 0.7]} deps={[label, col]} draw={(ctx, w, h) => { ctx.fillStyle = col; ctx.fillRect(0, 0, w, h); ctx.fillStyle = "#ffffff"; ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.font = `900 ${Math.min(h * 0.5, (w * 1.6) / Math.max(4, label.length))}px "Luckiest Guy", sans-serif`; ctx.fillText(label, w / 2, h / 2); }} /> : null}
      </>);
      break;
    case "banner_stand":
      body = (<>
        <mesh {...rc} position={[0, 1.3, 0]}><cylinderGeometry args={[0.03, 0.03, 2.6, 6]} /><M c="#2b2f3a" /></mesh>
        <mesh {...rc} position={[0, 0.03, 0]}><cylinderGeometry args={[0.3, 0.3, 0.06, 16]} /><M c="#2b2f3a" /></mesh>
        <mesh {...rc} position={[0.36, 1.6, 0]}><boxGeometry args={[0.7, 1.7, 0.02]} /><M /></mesh>
        {label && !ghost ? <BannerMesh pos={[0.36, 1.6, 0.02]} size={[0.66, 1.62]} deps={[label, col]} draw={(ctx, w, h) => { ctx.fillStyle = col; ctx.fillRect(0, 0, w, h); ctx.save(); ctx.translate(w / 2, h / 2); ctx.rotate(-Math.PI / 2); ctx.fillStyle = "#ffffff"; ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.font = `900 ${Math.min(w * 0.6, (h * 1.5) / Math.max(4, label.length))}px "Luckiest Guy", sans-serif`; ctx.fillText(label, 0, 0); ctx.restore(); }} /> : null}
      </>);
      break;
    case "trophy":
      body = (<>
        <mesh {...rc} position={[0, 0.45, 0]}><cylinderGeometry args={[0.35, 0.4, 0.9, 16]} /><M c="#1b1f2b" /></mesh>
        <mesh {...rc} position={[0, 1.05, 0]}><cylinderGeometry args={[0.12, 0.08, 0.3, 14]} /><M c="#d8d8d8" metal={0.95} rough={0.15} /></mesh>
        <mesh {...rc} position={[0, 1.32, 0]}><cylinderGeometry args={[0.2, 0.1, 0.26, 16]} /><M c="#d8d8d8" metal={0.95} rough={0.15} /></mesh>
        <mesh {...rc} position={[0, 1.15, 0]}><boxGeometry args={[0.8, 0.8, 0.8]} /><meshStandardMaterial color="#cfe8ff" transparent opacity={ghost ? 0.15 : 0.22} roughness={0.05} /></mesh>
      </>);
      break;
    case "speaker":
      body = (<>
        {[0.3, 0.9].map((y) => <mesh {...rc} key={y} position={[0, y, 0]}><boxGeometry args={[0.6, 0.58, 0.5]} /><M c="#15171d" rough={0.9} /></mesh>)}
        {[0.3, 0.9].map((y) => <mesh {...rc} key={`c${y}`} position={[0, y, 0.26]} rotation={[Math.PI / 2, 0, 0]}><cylinderGeometry args={[0.2, 0.2, 0.02, 18]} /><M c={col} /></mesh>)}
      </>);
      break;
    case "drum":
      body = (<>
        <mesh {...rc} position={[0, 0.55, 0]} rotation={[0, 0, Math.PI / 2]}><cylinderGeometry args={[0.42, 0.42, 0.5, 20]} /><M /></mesh>
        <mesh {...rc} position={[0, 0.2, 0]}><boxGeometry args={[0.5, 0.4, 0.6]} /><M c="#2b2f3a" /></mesh>
      </>);
      break;
    case "spotlight":
      body = (<>
        {[0, 2.1, 4.2].map((r) => <mesh {...rc} key={r} position={[Math.cos(r) * 0.25, 0.4, Math.sin(r) * 0.25]} rotation={[Math.sin(r) * 0.3, 0, -Math.cos(r) * 0.3]}><cylinderGeometry args={[0.02, 0.02, 0.85, 5]} /><M c="#2b2f3a" /></mesh>)}
        <mesh {...rc} position={[0, 0.95, 0]} rotation={[-0.6, 0, 0]}><cylinderGeometry args={[0.18, 0.12, 0.45, 14]} /><M c="#2b2f3a" /></mesh>
        <mesh {...rc} position={[0, 1.08, 0.15]} rotation={[-0.6 + Math.PI / 2, 0, 0]}><circleGeometry args={[0.17, 16]} /><M c="#ffffff" emissive={col} /></mesh>
      </>);
      break;
    case "cannon":
      body = (<>
        <mesh {...rc} position={[0, 0.25, 0]}><boxGeometry args={[0.6, 0.5, 0.6]} /><M c="#2b2f3a" /></mesh>
        <mesh {...rc} position={[0, 0.7, 0.2]} rotation={[0.8, 0, 0]}><cylinderGeometry args={[0.12, 0.14, 0.9, 14]} /><M metal={0.5} rough={0.35} /></mesh>
      </>);
      break;
    case "stage":
      body = (<>
        <mesh {...rc} position={[0, 0.15, 0]}><boxGeometry args={[3, 0.3, 2]} /><M c="#1b1f2b" /></mesh>
        <mesh {...rc} position={[0, 0.31, 0]}><boxGeometry args={[2.8, 0.02, 1.8]} /><M /></mesh>
      </>);
      break;
    case "camera":
      body = (<>
        <mesh {...rc} position={[0, 0.55, 0]}><cylinderGeometry args={[0.05, 0.08, 1.1, 8]} /><M c="#2b2f3a" /></mesh>
        <mesh {...rc} position={[0, 1.2, 0]}><boxGeometry args={[0.3, 0.3, 0.6]} /><M c="#15171d" /></mesh>
        <mesh {...rc} position={[0, 1.2, 0.36]} rotation={[Math.PI / 2, 0, 0]}><cylinderGeometry args={[0.1, 0.12, 0.2, 14]} /><M c="#0b0b0b" metal={0.4} rough={0.2} /></mesh>
      </>);
      break;
    case "plant":
      body = (<>
        <mesh {...rc} position={[0, 0.25, 0]}><cylinderGeometry args={[0.3, 0.24, 0.5, 14]} /><M /></mesh>
        <mesh {...rc} position={[0, 0.78, 0]}><sphereGeometry args={[0.42, 12, 10]} /><M c="#2f7d3a" rough={0.9} /></mesh>
      </>);
      break;
    default:
      body = <mesh {...rc} position={[0, 0.4, 0]}><boxGeometry args={[0.8, 0.8, 0.8]} /><M /></mesh>;
  }
  return (
    <group position={[Number(p.x || 0), Number(p.y || 0), Number(p.z || 0)]} rotation={[0, (Number(p.rot || 0) * Math.PI) / 180, 0]} scale={Number(p.scale || 1)} userData={ghost ? { ghost: true } : { propId: p.id }}>
      {body}
      {selected ? <mesh raycast={() => null} position={[0, 0.02, 0]} rotation={[-Math.PI / 2, 0, 0]}><ringGeometry args={[0.9, 1.05, 32]} /><meshBasicMaterial color="#ffe23a" depthTest={false} /></mesh> : null}
    </group>
  );
}

function ArenaProps({ props, tools }) {
  const drag = React.useContext(DragCtx);
  return (props || []).map((p) => (
    <Pick key={p.id} id={`prop:${p.id}`} tools={tools}>
      <group onPointerDown={(e) => { if (!tools || tools.placeKind || p.locked || tools.sel !== `prop:${p.id}`) return; e.stopPropagation(); drag?.start(p); }}>
        <ArenaProp p={p} selected={tools?.sel === `prop:${p.id}`} />
      </group>
    </Pick>
  ));
}

/**
 * Pointer layer over the whole building: shows the ghost while placing, and moves a picked prop
 * across the floor and stands (grid snap, axis lock) while its drag is held.
 */
function PlaceLayer({ tools, children }) {
  const controls = useThree((s) => s.controls);
  const [ghost, setGhost] = useState(null);
  const drag = useRef(null);
  const raf = useRef(0);
  const snapV = (v) => (tools?.grid > 0 ? Math.round(v / tools.grid) * tools.grid : Math.round(v * 10) / 10);
  const surface = (e, skip) => (e.intersections || []).find((h) => !h.object.userData?.ghost && !h.object.userData?.noFloor && !inProp(h.object, skip));
  const ctx = useMemo(() => ({
    start: (p) => {
      drag.current = { id: p.id, x0: Number(p.x || 0), z0: Number(p.z || 0) };
      if (controls) controls.enabled = false;
    },
  }), [controls]);
  useEffect(() => {
    const up = () => {
      if (drag.current) { drag.current = null; if (controls) controls.enabled = true; }
    };
    window.addEventListener("pointerup", up);
    return () => window.removeEventListener("pointerup", up);
  }, [controls]);
  useEffect(() => { if (!tools?.placeKind) setGhost(null); }, [tools?.placeKind]);
  if (!tools) return children;
  return (
    <DragCtx.Provider value={ctx}>
      <group
        onPointerMove={(e) => {
          if (tools.placeKind) {
            const h = surface(e, null);
            if (!h) return;
            setGhost({ x: snapV(h.point.x), y: Math.max(0, Math.round(h.point.y * 100) / 100), z: snapV(h.point.z) });
            return;
          }
          const d = drag.current;
          if (!d) return;
          const h = surface(e, d.id);
          if (!h) return;
          let x = snapV(h.point.x);
          let z = snapV(h.point.z);
          if (tools.lock === "x") z = d.z0;
          if (tools.lock === "z") x = d.x0;
          const y = Math.max(0, Math.round(h.point.y * 100) / 100);
          cancelAnimationFrame(raf.current);
          raf.current = requestAnimationFrame(() => tools.onMoveProp(d.id, { x, y, z }));
        }}
        onClick={(e) => {
          if (!tools.placeKind || !ghost || e.delta > 5) return;
          e.stopPropagation();
          tools.onPlace({ kind: tools.placeKind, ...ghost, rot: tools.placeRot || 0 });
        }}>
        {children}
      </group>
      {ghost && tools.placeKind ? (
        <>
          <ArenaProp ghost p={{ id: "ghost", kind: tools.placeKind, ...ghost, rot: tools.placeRot || 0, scale: tools.placeScale || 1, color: tools.placeColor, text: "" }} />
          <mesh raycast={() => null} position={[ghost.x, ghost.y + 0.03, ghost.z]} rotation={[-Math.PI / 2, 0, 0]}>
            <ringGeometry args={[0.1, 0.18, 16]} /><meshBasicMaterial color="#ff2bd6" depthTest={false} />
          </mesh>
        </>
      ) : null}
    </DragCtx.Provider>
  );
}

export const WALK_SPAWNS = [["ice", "Centre ice"], ["tunnel", "Home tunnel"], ["concourse", "Concourse"], ["lower", "Lower bowl seat"], ["upper", "Upper deck"]];

/**
 * First-person walk: WASD / arrows to move, Shift to run, drag to look around. The camera keeps
 * eye height above whatever is under it (ice, steps, decks) and can climb a row at a time.
 */
function WalkRig({ spawn, layout, a, onPos }) {
  const camera = useThree((s) => s.camera);
  const gl = useThree((s) => s.gl);
  const scene = useThree((s) => s.scene);
  const keys = useRef({});
  const look = useRef({ yaw: 0, pitch: -0.05, drag: null });
  const ray = useMemo(() => new THREE.Raycaster(), []);
  const ground = useRef(0);
  const frame = useRef(0);
  const EYE = 0.95;
  useEffect(() => {
    const outer = layout.fp.gap + layout.L * layout.fp.depth;
    const tp = TUNNEL_POS[a.tunnel_home] || TUNNEL_POS.sw;
    const P = {
      ice: [0, 0.1, RZ * 0.4],
      tunnel: [tp[0], 0.1, tp[1]],
      concourse: [0, layout.lowerTop + 0.2, RZ + outer + 0.8],
      lower: [RX * 0.3, 0.65 + layout.L * layout.fp.rise * 0.5, RZ + layout.fp.gap + layout.L * layout.fp.depth * 0.5],
      upper: [0, layout.Lu ? layout.upperY + 1 : layout.lowerTop + 1, layout.Lu ? layout.d0 + layout.Lu * layout.fp.depth * 0.6 : RZ + outer],
    }[spawn] || [0, 0.1, RZ * 0.4];
    camera.position.set(P[0], P[1] + EYE, P[2]);
    ground.current = P[1];
    look.current.yaw = Math.atan2(P[0], P[2]);
    look.current.pitch = spawn === "ice" || spawn === "tunnel" ? -0.02 : -0.25;
  }, [spawn, layout, a.tunnel_home, camera]);
  useEffect(() => {
    const typing = (e) => /input|textarea|select/i.test(e.target?.tagName || "");
    const kd = (e) => { if (typing(e)) return; keys.current[e.key.toLowerCase()] = true; if (["arrowup", "arrowdown", "arrowleft", "arrowright", " "].includes(e.key.toLowerCase())) e.preventDefault(); };
    const ku = (e) => { keys.current[e.key.toLowerCase()] = false; };
    const el = gl.domElement;
    const pd = (e) => { look.current.drag = { x: e.clientX, y: e.clientY, yaw: look.current.yaw, pitch: look.current.pitch }; };
    const pm = (e) => {
      const d = look.current.drag;
      if (!d) return;
      look.current.yaw = d.yaw - (e.clientX - d.x) * 0.005;
      look.current.pitch = Math.max(-1.3, Math.min(1.1, d.pitch - (e.clientY - d.y) * 0.005));
    };
    const pu = () => { look.current.drag = null; };
    window.addEventListener("keydown", kd);
    window.addEventListener("keyup", ku);
    el.addEventListener("pointerdown", pd);
    window.addEventListener("pointermove", pm);
    window.addEventListener("pointerup", pu);
    return () => {
      window.removeEventListener("keydown", kd);
      window.removeEventListener("keyup", ku);
      el.removeEventListener("pointerdown", pd);
      window.removeEventListener("pointermove", pm);
      window.removeEventListener("pointerup", pu);
    };
  }, [gl]);
  const floorAt = (x, z, fromY) => {
    ray.set(new THREE.Vector3(x, fromY + 1.2, z), new THREE.Vector3(0, -1, 0));
    ray.far = 30;
    const hit = ray.intersectObjects(scene.children, true).find((h) => !h.object.userData?.noFloor && !h.object.userData?.ghost && h.object.type !== "LineSegments");
    return hit ? hit.point.y : null;
  };
  useFrame((_, dt) => {
    const k = keys.current;
    const sp = (k.shift ? 9 : 4.5) * Math.min(dt, 0.05);
    const turn = (k.q ? 1 : 0) - (k.e ? 1 : 0);
    look.current.yaw += turn * 1.8 * Math.min(dt, 0.05);
    const f = (k.w || k.arrowup ? 1 : 0) - (k.s || k.arrowdown ? 1 : 0);
    const st = (k.d || k.arrowright ? 1 : 0) - (k.a || k.arrowleft ? 1 : 0);
    const yaw = look.current.yaw;
    if (f || st) {
      const nx = camera.position.x - Math.sin(yaw) * f * sp + Math.cos(yaw) * st * sp;
      const nz = camera.position.z - Math.cos(yaw) * f * sp - Math.sin(yaw) * st * sp;
      const feet = camera.position.y - EYE;
      const g = floorAt(nx, nz, feet);
      if (g == null || g - feet < 1.0) {
        camera.position.x = Math.max(-70, Math.min(70, nx));
        camera.position.z = Math.max(-70, Math.min(70, nz));
        if (g != null) ground.current = g;
      }
    }
    frame.current += 1;
    if (frame.current % 6 === 0) {
      const g = floorAt(camera.position.x, camera.position.z, camera.position.y - EYE);
      if (g != null) ground.current = g;
      onPos?.(camera.position.x, camera.position.z);
    }
    camera.position.y += (ground.current + EYE - camera.position.y) * Math.min(1, dt * 10);
    camera.rotation.set(look.current.pitch, yaw, 0, "YXZ");
  });
  return null;
}

/** The whole building for the arena studio (and the indoor showcase). */
function ArenaBuilding({ ident, a, crest, logo, layout, seatCols, crowdCols, iceImg, history, ev, cue, camPreset, empty, jerseyImg, autoRotate, tools = null }) {
  const P = (id, node) => (tools ? <Pick id={id} tools={tools}>{node}</Pick> : node);
  const walk = tools?.walk || null;
  const crestImg = useCrestImg(crest, logo);
  const colors = ident.colors;
  const t = cue ? cue.t : 0;
  const roofY = Math.max(layout.top + 5, 13);
  const span = RX + layout.outer;
  const boardY = roofY - 3 - (1 - Number(a.board_height ?? 0.5)) * 4;
  const titles = (history?.summary?.championships || []).map(Number).filter(Boolean);
  const retired = Object.entries(history?.retired_numbers || {});
  // cue timeline
  const steps = cue?.kind === "pregame" ? (a.pregame?.length ? a.pregame : ["lights_down", "tunnel", "projection", "intros", "lights_up"]) : [];
  const stepAt = steps[Math.min(steps.length - 1, Math.floor(t / 1.6))];
  const pregameDark = cue?.kind === "pregame" && stepAt !== "lights_up";
  const goal = cue?.kind === "goal" && t < 4.5;
  const pp = (cue?.kind === "pp" || cue?.kind === "pk") && t < 3.5;
  let bowl = (Number(a.light_lower ?? 60) + Number(a.light_upper ?? 55)) / 200;
  let ice = Number(a.light_ice ?? 90) / 100;
  if (pregameDark) { bowl *= 0.15; ice *= stepAt === "lights_down" ? 0.25 : 0.45; }
  if (ev?.kind === "ceremony") bowl *= 0.5;
  const strobe = goal && a.goal_cue === "strobe" ? (Math.floor(t * 8) % 2 ? 1.8 : 0.4) : 1;
  const tone = a.lights === "warm" ? "#ffe2b8" : a.lights === "cool" ? "#cfe3ff" : "#ffffff";
  const ribbonText = goal ? "GOAL! GOAL! GOAL!" : pp ? (cue.kind === "pp" ? (a.pp_text || "POWER PLAY") : (a.pk_text || "PENALTY KILL"))
    : cue?.kind === "pregame" && stepAt === "intros" ? `INTRODUCING YOUR ${String(ident.nickname || "").toUpperCase()}`
      : ev?.ribbon || ({ score: `VIS 1 · ${ident.abbreviation || "HOM"} 2 · 2ND 12:47`, sponsor: (a.board_ads || []).map((x) => x.name).join(" · ") || "YOUR AD HERE", intro: `HERE COME YOUR ${String(ident.nickname || "").toUpperCase()}`, prompt: "MAKE SOME NOISE!" }[a.ribbon_lower]);
  const endsText = ev?.ribbon || ({ score: `${ident.abbreviation || "HOM"} 2 · VIS 1`, sponsor: (a.board_ads || []).map((x) => x.name).join(" · ") || "YOUR AD HERE", intro: `${String(ident.name || "").toUpperCase()}`, prompt: "LET'S GO!" }[a.ribbon_ends]);
  const ribbonCol = pp ? a.pp_color : a.ribbon_color;
  const faceState = goal ? { goal: true } : cue?.kind === "pregame" && stepAt === "intros" ? { message: "STARTING LINEUP" } : { pp2: false };
  const lowerOuter = layout.fp.gap + layout.L * layout.fp.depth;
  return (
    <>
      <color attach="background" args={[a.roof === "open" ? "#0d1a44" : "#050a1c"]} />
      <ambientLight intensity={(0.12 + bowl * 0.45) * strobe} color={goal && a.goal_cue === "team" ? (Math.floor(t * 3) % 2 ? colors.primary : colors.secondary) : tone} />
      <hemisphereLight args={[tone, "#0b1430", 0.25 + bowl * 0.3]} />
      <spotLight position={[0, roofY - 1, 0]} angle={0.75} penumbra={0.5} intensity={60 + ice * 260} color={tone} />
      <directionalLight position={[8, 22, 10]} intensity={0.25 + bowl * 0.8} />
      {a.lights === "show" && !pregameDark ? (
        <>
          <spotLight position={[-14, roofY - 2, 0]} angle={0.5} penumbra={0.6} intensity={60 * (goal && a.goal_cue === "sweep" ? 3 : 1)} color={colors.primary} />
          <spotLight position={[14, roofY - 2, 0]} angle={0.5} penumbra={0.6} intensity={60 * (goal && a.goal_cue === "sweep" ? 3 : 1)} color={colors.secondary} />
        </>
      ) : null}
      {pp ? <pointLight position={[0, 6, 0]} intensity={60} distance={40} color={a.pp_color} /> : null}
      <PlaceLayer tools={tools}>
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -0.02, 0]}><planeGeometry args={[200, 200]} /><meshStandardMaterial color="#0b1022" roughness={1} /></mesh>
      {P("rink", <RinkV2 a={a} colors={colors} crestImg={crestImg} iceImg={iceImg} abbr={ident.abbreviation} showCrest={!crest && !!logo} />)}
      {tools ? <Pick id="seats" tools={tools} noBox><SeatBlocks layout={layout} colors={seatCols} /></Pick> : <SeatBlocks layout={layout} colors={seatCols} />}
      {tools?.selSection ? layout.blocks.filter((b) => b.sec === tools.selSection).map((b) => (
        <mesh key={b.i} raycast={() => null} renderOrder={9} position={[b.x + b.nx * b.dd * 0.5, b.y - b.h * 0.5 + 0.05, b.z + b.nz * b.dd * 0.5]} rotation={[0, Math.atan2(b.nx, b.nz), 0]}>
          <boxGeometry args={[b.w + 0.04, b.h + 0.14, b.dd + 0.04]} /><meshBasicMaterial color="#ffe23a" transparent opacity={0.35} depthTest={false} />
        </mesh>
      )) : null}
      {!empty ? <Crowd layout={layout} colors={crowdCols} wave={ev?.kind === "playoffs" || goal} /> : <Resurfacer a={a} />}
      {P("ribbon", <>
        <Ribbon d={lowerOuter + 0.05} y0={layout.lowerTop + 0.15} y1={layout.lowerTop + 0.85} curved={a.corner_shape !== "square"} text={ribbonText} color={ribbonCol} glow={goal ? 1.4 : 1} />
        {layout.Lu ? <Ribbon d={layout.d0 - 0.05} y0={layout.upperY - layout.fp.rise - 0.9} y1={layout.upperY - layout.fp.rise - 0.15} curved={a.corner_shape !== "square"} text={endsText} color={a.ribbon_color} /> : null}
      </>)}
      <GoalLights a={a} flash={goal} />
      {!jerseyImg ? P("scoreboard", <ScoreboardV2 a={a} ident={ident} y={boardY} state={faceState} />) : null}
      {P("roof", <RoofV2 a={a} roofY={roofY} span={span} />)}
      {P("signature", <SignatureFeature a={a} layout={layout} roofY={roofY} />)}
      {P("banners", <RafterBanners a={{ ...a, _wallY: layout.lowerTop + 2 }} ident={ident} titles={titles} retired={retired} crestImg={crestImg} y={roofY - 3.2} ev={ev} />)}
      {P("supporters", <SupportersKit a={a} layout={layout} />)}
      {P("tunnels", <>
        <Tunnel spot={a.tunnel_home} a={a} home lit={cue?.kind === "pregame" && ["tunnel", "intros"].includes(stepAt)} />
        <Tunnel spot={a.tunnel_away} a={a} home={false} lit={false} />
      </>)}
      <ArenaProps props={a.props} tools={tools} />
      {cue?.kind === "pregame" && stepAt === "projection" ? <Projection kind={a.projection === "none" ? "crest" : a.projection} crestImg={crestImg} t={(t % 1.6) / 1.6} a={a} history={history} /> : null}
      {cue?.kind === "pregame" && stepAt === "banner_drop" ? <BannerMesh pos={[0, roofY - 2 - Math.min(1, (t % 1.6) / 1.2) * 5, 0]} size={[5, 6]} deps={[crestImg, a.banner_color]} draw={(ctx, w, h) => { ctx.fillStyle = a.banner_color; ctx.fillRect(0, 0, w, h); if (crestImg) ctx.drawImage(crestImg, w * 0.1, h * 0.2, w * 0.8, w * 0.8); }} /> : null}
      {ev?.kind === "ceremony" ? (
        <group>
          <mesh position={[(TUNNEL_POS[a.tunnel_home] || TUNNEL_POS.sw)[0] / 2, 0.03, (TUNNEL_POS[a.tunnel_home] || TUNNEL_POS.sw)[1] / 2]} rotation={[-Math.PI / 2, 0, -Math.atan2((TUNNEL_POS[a.tunnel_home] || TUNNEL_POS.sw)[1], (TUNNEL_POS[a.tunnel_home] || TUNNEL_POS.sw)[0])]}>
            <planeGeometry args={[Math.hypot(RX, RZ), 1]} /><meshStandardMaterial color="#B3121F" />
          </mesh>
          <mesh position={[0, 0.4, 0]}><boxGeometry args={[2.2, 0.8, 1.2]} /><meshStandardMaterial color="#0b1430" /></mesh>
          <spotLight position={[0, roofY - 2, 3]} angle={0.25} penumbra={0.4} intensity={300} color="#fff3d0" />
        </group>
      ) : null}
      {jerseyImg ? <JerseyBanner img={jerseyImg} y={7} z={0} /> : null}
      </PlaceLayer>
      {walk ? <WalkRig spawn={walk} layout={layout} a={a} /> : (
        <OrbitControls makeDefault enablePan={false} minDistance={3} maxDistance={120} maxPolarAngle={Math.PI * 0.49} autoRotate={autoRotate && !tools?.placeKind} autoRotateSpeed={0.6} target={[0, 2, 0]} />
      )}
      {camPreset && !walk ? <CameraRig preset={camPreset} a={a} layout={layout} /> : null}
    </>
  );
}

// ------------------------------------------------------------------ Arena Studio
const LAYOUT_KEYS = ["footprint", "capacity", "corner_shape", "end_w", "end_e", "overhang", "aisle_count", "feature_stair", "corners"];

function ArenaStudio({ ident, options, canEdit, edit, crest, logo, preview, dim, setDim, pixel, stageRef, brand, history = {}, spin }) {
  const [view, setView] = useState(dim === "3d" ? "3d" : "bowl");
  const [leftTab, setLeftTab] = useState("building");
  const [sel, setSel] = useState(null);
  const [event, setEvent] = useState("regular");
  const [tier, setTier] = useState("both");
  const [showCrowd, setShowCrowd] = useState(true);
  const [wear, setWear] = useState("opening");
  const [face, setFace] = useState({ pp2: false, pp1: false, goal: false });
  const [cam, setCam] = useState("broadcast");
  const [cue, setCue] = useState(null);
  const [empty, setEmpty] = useState(false);
  const [eraLabel, setEraLabel] = useState("");
  const [tool3d, setTool3d] = useState("select"); // select | place | walk
  const [placeKind, setPlaceKind] = useState("statue");
  const [placeRot, setPlaceRot] = useState(0);
  const [placeScale, setPlaceScale] = useState(1);
  const [placeColor, setPlaceColor] = useState(null);
  const [grid3d, setGrid3d] = useState(0.5);
  const [lock3d, setLock3d] = useState("free");
  const [walkSpawn, setWalkSpawn] = useState("ice");
  const [iceSvg, setIceSvg] = useState(null);
  const iceRef = useCallback((el) => setIceSvg(el ? el.querySelector("svg") : null), []);
  useEffect(() => { if (dim === "3d") setView("3d"); else if (view === "3d") setView("bowl"); }, [dim]); // eslint-disable-line react-hooks/exhaustive-deps
  const go = (v) => { setView(v); setDim(v === "3d" ? "3d" : "2d"); };

  const base = arenaOf(ident);
  const { a, ev, era } = eventArena(base, event);
  const c = ident.colors || {};
  const layoutKey = JSON.stringify(LAYOUT_KEYS.map((k) => a[k]));
  const layout = useMemo(() => arenaLayout(a), [layoutKey]); // eslint-disable-line react-hooks/exhaustive-deps
  const seatCols = useMemo(() => seatColors(a, layout, ev), [layout, a.seat_color, a.seat_accent, a.stair_color, a.supporters_spot, a.supporters_color, a.mosaic_text, a.mosaic_end, a.mosaic_color, a.towel_color, JSON.stringify(a.seat_paint), ev?.kind, ev?.mosaic]); // eslint-disable-line react-hooks/exhaustive-deps
  const crowdCols = useMemo(() => crowdColors(a, layout, ident, ev), [layout, a.crowd_home, a.crowd_throwback, a.supporters_spot, a.supporters_color, a.towel_color, c.primary, c.secondary, ev?.kind]); // eslint-disable-line react-hooks/exhaustive-deps
  const iceKey = JSON.stringify([a.ice_tint, a.center_line, a.ice_logo, a.ice_logo_scale, a.redline_motif, a.nz_marks, a.nz_text, a.circle_detail, a.ice_sheen, wear, crest, ev?.kind]);
  const iceImg = useSvgImage(view === "3d" ? iceSvg : null, iceKey);

  // cue clock
  useEffect(() => {
    if (!cue) return undefined;
    const len = cue.kind === "pregame" ? (a.pregame?.length || 5) * 1.6 + 0.4 : cue.kind === "goal" ? 4.6 : 3.6;
    const id = setInterval(() => {
      const t = (performance.now() - cue.start) / 1000;
      if (t > len) { setCue(null); return; }
      setCue((q) => (q ? { ...q, t } : q));
    }, 90);
    return () => clearInterval(id);
  }, [cue?.start]); // eslint-disable-line react-hooks/exhaustive-deps
  const play = (kind) => { go("3d"); setCue({ kind, start: performance.now(), t: 0 }); };
  useEffect(() => {
    if (tool3d !== "place") return undefined;
    const kd = (e) => {
      if (/input|textarea|select/i.test(e.target?.tagName || "")) return;
      if (e.key === "r" || e.key === "R") setPlaceRot((r) => ((r + (e.shiftKey ? -15 : 15) + 540) % 360) - 180);
      if (e.key === "Escape") setTool3d("select");
    };
    window.addEventListener("keydown", kd);
    return () => window.removeEventListener("keydown", kd);
  }, [tool3d]);

  const setA = (k, v) => edit((d) => { d.arena = { ...arenaOf(d), [k]: v, customized: true }; });
  const editA = (fn) => edit((d) => { const x = { ...arenaOf(d), customized: true }; fn(x); d.arena = x; });
  const report = brand?.arena || null;
  const sc = report?.scores;
  const props3d = Array.isArray(a.props) ? a.props : [];
  const selProp = sel?.t === "prop" ? props3d.find((p) => p.id === sel.id) : null;
  const setProp = (id, patch) => editA((x) => { x.props = (x.props || []).map((p) => (p.id === id ? { ...p, ...patch } : p)); });
  const tools3d = canEdit && !era ? {
    sel: sel?.t === "part" ? sel.k : sel?.t === "ice" ? "rink" : sel?.t === "section" ? "seats" : sel?.t === "prop" ? `prop:${sel.id}` : null,
    selVersion: JSON.stringify(selProp ? [selProp.x, selProp.y, selProp.z, selProp.scale, selProp.rot] : sel),
    selSection: sel?.t === "section" ? sel.id : null,
    onPick: (id, e) => {
      if (id === "rink") setSel({ t: "ice" });
      else if (id === "seats") {
        const b = layout.blocks[e?.instanceId];
        if (b) setSel({ t: "section", id: b.sec, part: b.part, tier: b.tier });
      } else if (id.startsWith("prop:")) setSel({ t: "prop", id: id.slice(5) });
      else setSel({ t: "part", k: id });
    },
    placeKind: tool3d === "place" ? placeKind : null,
    placeRot, placeScale, placeColor: placeColor || c.primary,
    grid: grid3d, lock: lock3d,
    onPlace: (p) => {
      const id = newId("p");
      editA((x) => { x.props = [...(x.props || []), { id, color: placeColor || c.primary, scale: placeScale, text: ["sign", "banner_stand"].includes(p.kind) ? String(ident.nickname || "").toUpperCase().slice(0, 20) : "", ...p }].slice(-40); });
      setSel({ t: "prop", id });
    },
    onMoveProp: (id, pos) => setProp(id, pos),
    walk: tool3d === "walk" ? walkSpawn : null,
  } : null;
  const palette = [c.primary, c.secondary, c.accent, c.neutral, ...EXTRA_SWATCHES].filter(Boolean);

  const sw = (value, onPick) => (
    <div className="ds-swatches ds-swatches--sm">
      {palette.map((col, i) => <button key={`${col}-${i}`} type="button" style={{ background: col }} className={String(value || "").toUpperCase() === String(col).toUpperCase() ? "is-on" : ""} onClick={() => onPick(String(col).toUpperCase())} aria-label={col} />)}
      <label className="ds-swatches__custom"><input type="color" value={/^#[0-9a-f]{6}$/i.test(value || "") ? value : "#000000"} onChange={(e) => onPick(e.target.value.toUpperCase())} />+</label>
    </div>
  );
  const colorRow = (label, k) => <><span className="ds-label">{label}</span>{sw(a[k], (v) => setA(k, v))}</>;
  const slider = (label, k, lo, hi, step, fmt) => (
    <label className="ds-row ds-row--slider"><span>{label}</span><input type="range" min={lo} max={hi} step={step} value={Number(a[k] ?? lo)} onChange={(e) => setA(k, Number(e.target.value))} /><code>{fmt ? fmt(a[k]) : Number(a[k]).toFixed(step < 1 ? 2 : 0)}</code></label>
  );
  const check = (label, k) => <label className="ds-check"><input type="checkbox" checked={!!a[k]} onChange={(e) => setA(k, e.target.checked)} /><span>{label}</span></label>;
  const text = (label, k, max, ph) => <label className="ds-row"><span>{label}</span><input maxLength={max} placeholder={ph} value={a[k] || ""} onChange={(e) => setA(k, e.target.value)} /></label>;
  const chips = (k, opts, labels) => <Chips value={a[k]} options={opts} labels={labels} onPick={(v) => setA(k, v)} />;
  const sec = (title, body, open = false) => <details className="js-sec" open={open}><summary>{title}</summary><div className="js-sec__body">{body}</div></details>;
  const names = [...new Set([history?.captains?.captain?.name, ...((history?.captains?.alternates || []).map((x) => x.name)), history?.summary?.most_games?.name,
    history?.summary?.top_homegrown?.name, ...Object.values(history?.retired_numbers || {}).map((r) => r.name)].filter(Boolean))];
  const disabled = !canEdit || !!era;

  const eraSave = () => editA((x) => {
    const snap = { ...x };
    delete snap.eras;
    delete snap.events;
    x.eras = [...(x.eras || []), { label: (eraLabel || `${x.name} ${new Date().getFullYear()}`).slice(0, 24), season: new Date().getFullYear(), arena: snap }].slice(-4);
  });

  // ---- right panel
  const right = () => {
    if (sel?.t === "section") {
      const partName = { w: "West end", e: "East end", n: "Far side", s: "Camera side" }[sel.part] || `${CORNER_LABEL[sel.part] || ""} corner`;
      const isEnd = sel.part === "w" || sel.part === "e";
      const isCorner = sel.part.length === 2;
      return (
        <>
          <h4 className="js-right__title">Section {sel.id}</h4>
          <p className="ds-hint">{sel.tier === "U" ? "Upper deck" : "Lower bowl"} · {partName}</p>
          <span className="ds-label">Paint this section</span>
          {sw((a.seat_paint || {})[sel.id], (v) => editA((x) => { x.seat_paint = { ...(x.seat_paint || {}), [sel.id]: v }; }))}
          <div className="ds-btnrow">
            <button type="button" className="ds-tool" onClick={() => editA((x) => { const p = { ...(x.seat_paint || {}) }; delete p[sel.id]; x.seat_paint = p; })}>Clear section</button>
            <button type="button" className="ds-tool" onClick={() => editA((x) => { x.seat_paint = {}; })}>Clear all paint</button>
          </div>
          <h4 className="js-right__title as-sub">{partName}</h4>
          {isEnd ? (
            <>
              <Chips value={a[`end_${sel.part}`]} options={["standard", "wall", "suites", "open"]} labels={{ wall: "supporters' wall", suites: "low stand + suites" }} onPick={(v) => setA(`end_${sel.part}`, v)} />
              {text("Stand name", `stand_${sel.part}`, 20, sel.part === "w" ? "The Kop" : "The Rafters End")}
              <div className="ds-btnrow"><button type="button" className="ds-tool" onClick={() => setA("feature_stair", a.feature_stair === sel.part ? "none" : sel.part)}>{a.feature_stair === sel.part ? "Remove" : "Add"} the bright central stair</button></div>
            </>
          ) : null}
          {isCorner ? <Chips value={(a.corners || {})[sel.part] || "seats"} options={["seats", "tunnel", "open", "deck"]} labels={{ open: "open concourse", deck: "party deck" }} onPick={(v) => editA((x) => { x.corners = { ...(x.corners || {}), [sel.part]: v }; })} /> : null}
          {!isCorner ? (
            <div className="ds-btnrow">
              <button type="button" className="ds-tool" onClick={() => setA("supporters_spot", a.supporters_spot === sel.part ? "none" : sel.part)}>{a.supporters_spot === sel.part ? "Move supporters off" : "Supporters' section here"}</button>
              <button type="button" className="ds-tool" onClick={() => editA((x) => { x.mosaic_end = sel.part; if (!x.mosaic_text) x.mosaic_text = (ident.abbreviation || "GO").slice(0, 3); })}>Seat mosaic here</button>
              <button type="button" className="ds-tool" onClick={() => setA("flags_spot", a.flags_spot === sel.part ? "none" : sel.part)}>{a.flags_spot === sel.part ? "Remove flags" : "Flag bearers here"}</button>
            </div>
          ) : null}
          <div className="ds-btnrow"><button type="button" className="ds-tool" onClick={() => { setCam(sel.part === a.supporters_spot ? "supporters" : "fan"); go("3d"); }}>See the ice from here</button></div>
        </>
      );
    }
    if (sel?.t === "ad") {
      const ad = (a.board_ads || [])[sel.i];
      const setAd = (patch) => editA((x) => { const ads = [...(x.board_ads || [])]; while (ads.length <= sel.i) ads.push({ name: "", color: "#FFFFFF", text: "#071233" }); ads[sel.i] = { ...ads[sel.i], ...patch }; x.board_ads = ads.slice(0, 12); });
      return (
        <>
          <h4 className="js-right__title">Board segment {sel.i + 1}</h4>
          <p className="ds-hint">{["Far side", "Far side", "Far side", "Far side", "Camera side", "Camera side", "Camera side", "Camera side", "West end", "West end", "East end", "East end"][sel.i]}: a sponsor here gets the same spot every season.</p>
          <label className="ds-row"><span>Sponsor</span><input maxLength={18} value={ad?.name || ""} placeholder="Northside Hardware" onChange={(e) => setAd({ name: e.target.value })} /></label>
          <span className="ds-label">Panel</span>{sw(ad?.color || "#FFFFFF", (v) => setAd({ color: v }))}
          <span className="ds-label">Lettering</span>{sw(ad?.text || "#071233", (v) => setAd({ text: v }))}
          <div className="ds-btnrow"><button type="button" className="ds-tool ds-tool--warn" onClick={() => editA((x) => { const ads = [...(x.board_ads || [])]; if (ads[sel.i]) ads[sel.i] = { ...ads[sel.i], name: "" }; x.board_ads = ads; })}>Clear</button></div>
        </>
      );
    }
    if (sel?.t === "ice") {
      return (
        <>
          <h4 className="js-right__title">Centre ice</h4>
          {chips("ice_logo", ["crest", "wordmark", "anniversary", "twin", "ring", "none"], { twin: "two facing logos", ring: "circular wordmark" })}
          {slider("Size", "ice_logo_scale", 0.5, 1.6, 0.05)}
          <span className="ds-label">Red line</span>
          {chips("redline_motif", ["none", "diamonds", "initials", "leaves", "stars", "dots"], { leaves: "maple leaves" })}
          <p className="ds-hint">The red line is drawn over the artwork the way the camera will see it. Check the Ice view.</p>
        </>
      );
    }
    if (sel?.t === "prop" && selProp) {
      const p = selProp;
      const dist = Math.hypot(p.x, p.z) * UNIT_FT;
      const toBoards = Math.hypot(Math.max(0, Math.abs(p.x) - RX), Math.max(0, Math.abs(p.z) - RZ)) * UNIT_FT;
      const num = (label, k, lo, hi, step) => (
        <label className="ds-row ds-row--slider"><span>{label}</span><input type="range" min={lo} max={hi} step={step} value={Number(p[k] ?? 0)} onChange={(e) => setProp(p.id, { [k]: Number(e.target.value) })} />
          <input className="as-num" type="number" min={lo} max={hi} step={step} value={Number(p[k] ?? 0)} onChange={(e) => { const v = Number(e.target.value); if (Number.isFinite(v)) setProp(p.id, { [k]: Math.max(lo, Math.min(hi, v)) }); }} /></label>
      );
      return (
        <>
          <h4 className="js-right__title">{PROP_LABEL[p.kind] || p.kind}</h4>
          <p className="ds-hint">{Math.round(dist)} ft from centre ice · {toBoards < 1 ? "on the ice" : `${Math.round(toBoards)} ft from the boards`} · {Math.round(p.y * UNIT_FT)} ft up</p>
          {["sign", "banner_stand", "stage"].includes(p.kind) ? <label className="ds-row"><span>Text</span><input maxLength={20} value={p.text || ""} onChange={(e) => setProp(p.id, { text: e.target.value })} /></label> : null}
          <span className="ds-label">Colour</span>{sw(p.color, (v) => setProp(p.id, { color: v }))}
          {num("X (across)", "x", -60, 60, 0.1)}
          {num("Z (depth)", "z", -60, 60, 0.1)}
          {num("Height", "y", 0, 30, 0.05)}
          {num("Turn", "rot", -180, 180, 1)}
          <div className="ds-btnrow">{[-90, -45, -15, 15, 45, 90].map((d) => <button key={d} type="button" className="ds-tool" onClick={() => setProp(p.id, { rot: ((Number(p.rot || 0) + d + 540) % 360) - 180 })}>{d > 0 ? `+${d}°` : `${d}°`}</button>)}</div>
          {num("Size", "scale", 0.3, 4, 0.05)}
          <div className="ds-btnrow">
            <button type="button" className="ds-tool" onClick={() => setProp(p.id, { x: Math.round(p.x), z: Math.round(p.z) })}>Snap to grid</button>
            <button type="button" className="ds-tool" onClick={() => setProp(p.id, { x: 0 })}>Centre line</button>
            <button type="button" className="ds-tool" onClick={() => { const id = newId("p"); editA((x) => { x.props = [...(x.props || []), { ...p, id, x: -p.x, rot: -Number(p.rot || 0) }].slice(-40); }); setSel({ t: "prop", id }); }}>Mirror copy</button>
            <button type="button" className="ds-tool" onClick={() => { const id = newId("p"); editA((x) => { x.props = [...(x.props || []), { ...p, id, x: Math.min(60, p.x + 1.5) }].slice(-40); }); setSel({ t: "prop", id }); }}>Duplicate</button>
            <button type="button" className="ds-tool" onClick={() => setProp(p.id, { locked: !p.locked })}>{p.locked ? "Unlock" : "Lock"}</button>
            <button type="button" className="ds-tool ds-tool--warn" onClick={() => { editA((x) => { x.props = (x.props || []).filter((q) => q.id !== p.id); }); setSel(null); }}>Delete</button>
          </div>
          <p className="ds-hint">In 3D: pick it, then drag it across the floor or stands. Axis lock keeps it on one line.</p>
        </>
      );
    }
    if (sel?.t === "part") {
      const ch = (k, labels) => chips(k, options?.arena_choices?.[k] || [], labels);
      const T = { scoreboard: "Scoreboard", roof: "Roof & lights", banners: "Rafters", signature: "Signature feature", supporters: "Supporters", tunnels: "Tunnels", ribbon: "Ribbon boards" }[sel.k] || sel.k;
      return (
        <>
          <h4 className="js-right__title">{T}</h4>
          {sel.k === "scoreboard" && (<>{ch("board")}<span className="ds-label">Face</span>{ch("board_face")}{slider("Hang height", "board_height", 0, 1, 0.05)}{colorRow("Frame", "board_frame")}{colorRow("Ring", "board_ring")}<div className="ds-btnrow"><button type="button" className="ds-tool" onClick={() => go("board")}>Open the scoreboard face</button></div></>)}
          {sel.k === "roof" && (<>{chips("roof", ["truss", "timber", "industrial", "modern", "open"])}{colorRow("Beams", "beam_color")}{slider("Beam spacing", "beam_spacing", 3, 10, 0.5)}{chips("lights", ["show", "warm", "cool"])}{slider("Ice lights", "light_ice", 0, 100, 1)}{slider("Lower bowl", "light_lower", 0, 100, 1)}{slider("Upper deck", "light_upper", 0, 100, 1)}{slider("Rafters", "light_rafters", 0, 100, 1)}</>)}
          {sel.k === "banners" && (<>{ch("banner_style")}<span className="ds-label">Retired numbers</span>{ch("retired_display")}{colorRow("Banner", "banner_color")}{colorRow("Banner lettering", "banner_text_color")}</>)}
          {sel.k === "signature" && (<>{ch("signature")}<p className="ds-hint">One feature people remember the building for.</p></>)}
          {sel.k === "supporters" && (<>{ch("supporters_spot", { none: "none", w: "west end", e: "east end", n: "far side", s: "camera side" })}{colorRow("Section colour", "supporters_color")}{text("Group name", "supporters_name", 24, "The North End")}{text("Banner", "supporters_banner", 24, "")}<span className="ds-label">Flag bearers</span>{ch("flags_spot")}</>)}
          {sel.k === "tunnels" && (<><span className="ds-label">Home tunnel</span>{ch("tunnel_home")}<span className="ds-label">Visitors' tunnel</span>{ch("tunnel_away")}<span className="ds-label">Style</span>{ch("tunnel_style")}{colorRow("Tunnel", "tunnel_color")}</>)}
          {sel.k === "ribbon" && (<><span className="ds-label">Lower ribbon</span>{ch("ribbon_lower")}<span className="ds-label">End ribbons</span>{ch("ribbon_ends")}{colorRow("Ribbon colour", "ribbon_color")}{colorRow("Power-play colour", "pp_color")}</>)}
          <div className="ds-btnrow"><button type="button" className="ds-tool" onClick={() => setSel(null)}>Done</button></div>
        </>
      );
    }
    if (sel?.t === "bench") {
      return (
        <>
          <h4 className="js-right__title">Benches</h4>
          {colorRow("Fascia", "bench_color")}{colorRow("Seats", "bench_seat")}{check("Wordmark on the bench (seen on line changes)", "bench_wordmark")}
        </>
      );
    }
    return (
      <>
        <h4 className="js-right__title">What the building does</h4>
        {sc ? (
          <div className="as-scores">
            {[["atmosphere", "Atmosphere", "home edge, playoff edge, fans"], ["comfort", "Comfort", "attendance"], ["heritage", "Heritage", "tradition, fans, free agents"]].map(([k, l, d]) => (
              <div key={k} className="as-score">
                <b>{l}</b><span className="as-score__bar"><i style={{ width: `${sc[k]}%` }} /><em style={{ left: `${report.neutral?.[k] || 50}%` }} /></span><code>{Math.round(sc[k])}</code>
                <small>{d}</small>
              </div>
            ))}
          </div>
        ) : <p className="ds-hint">Change anything and the projection appears here.</p>}
        {report ? (
          <>
            <ul className="as-fx">
              <li><span>Home edge</span><b>{report.fx.home_edge >= 0 ? "+" : ""}{report.fx.home_edge.toFixed(3)} goals a game</b></li>
              <li><span>Playoff home edge</span><b>+{report.fx.playoff_edge.toFixed(3)}</b></li>
              <li><span>Attendance</span><b>{report.fx.attendance >= 0 ? "+" : ""}{(report.fx.attendance * 100).toFixed(1)}%</b></li>
              <li><span>Weekly fan baseline</span><b>{report.fx.fan_lift >= 0 ? "+" : ""}{report.fx.fan_lift.toFixed(2)}</b></li>
              <li><span>Free-agent tradition</span><b>+{report.fx.tradition.toFixed(2)}</b></li>
            </ul>
            <span className="ds-label">Arena business ({money(report.revenue_delta_m)} vs an average barn{Number.isFinite(Number(report.delta_vs_live_m)) ? `, ${report.delta_vs_live_m >= 0 ? "+" : ""}${Number(report.delta_vs_live_m).toFixed(1)}M vs live` : ""})</span>
            <ul className="as-lines">{(report.lines || []).map((l) => <li key={l.key}><span>{l.label}</span><b className={l.m < 0 ? "is-neg" : ""}>{l.m >= 0 ? "+" : ""}{l.m.toFixed(2)}M</b></li>)}</ul>
            {report.notes?.length ? <p className="ds-hint">Fans notice {report.notes.join(", ")}.</p> : null}
          </>
        ) : null}
        <p className="ds-hint">Click a section on the bowl, a board segment or the ice to edit just that piece.</p>
      </>
    );
  };

  const fp = FOOTPRINTS[a.footprint] || FOOTPRINTS.modern;
  return (
    <div className="js as">
      <header className="js-top">
        <input className="js-kitname" maxLength={40} value={base.name} onChange={(e) => setA("name", e.target.value)} aria-label="Arena name" />
        <div className="js-slots as-events">
          {[["regular", "Regular night"], ["playoffs", "Playoffs"], ["rivalry", "Rivalry"], ["tournament", "Tournament"], ["ceremony", "Ceremony"]].map(([k, l]) => (
            <button key={k} type="button" className={event === k ? "is-on" : ""} onClick={() => { setEvent(k); if (k !== "regular" && !(base.events || {})[k]) { /* preview with defaults */ } }}>{l}</button>
          ))}
          {(base.eras || []).map((e, i) => <button key={`era${i}`} type="button" className={event === `era:${i}` ? "is-on" : ""} onClick={() => setEvent(`era:${i}`)}>{e.label}</button>)}
        </div>
        {sc ? (
          <div className="as-chips">
            <span>Atmosphere <b>{Math.round(sc.atmosphere)}</b></span><span>Comfort <b>{Math.round(sc.comfort)}</b></span><span>Heritage <b>{Math.round(sc.heritage)}</b></span>
            <span>Business <b>{report.revenue_delta_m >= 0 ? "+" : ""}{money(report.revenue_delta_m)}</b></span>
          </div>
        ) : null}
      </header>
      {era ? <p className="as-banner">Previewing the saved era “{era.label}”. Editing is off while you look around. <button type="button" className="ds-tool" onClick={() => editA((x) => { const keep = { eras: x.eras, events: x.events }; Object.assign(x, era.arena, keep); })} disabled={!canEdit}>Restore this building</button> <button type="button" className="ds-tool" onClick={() => setEvent("regular")}>Back to today</button></p> : null}
      {ev && !era ? <p className="as-banner">Previewing {event === "playoffs" ? "a playoff night" : event === "rivalry" ? "rivalry night" : event === "tournament" ? "the tournament setup" : "a ceremony"}. Its settings are under Fans &amp; events. The regular building isn't changed.</p> : null}
      <div className="js-body">
        <aside className="js-left">
          <div className="js-tabs as-tabs">{[["building", "Building"], ["ice", "Ice"], ["show", "Show"], ["history", "History"], ["fans", "Fans"], ["props", "3D build"]].map(([k, l]) => <button key={k} type="button" className={leftTab === k ? "is-on" : ""} onClick={() => setLeftTab(k)}>{l}</button>)}</div>
          <fieldset className="as-fields" disabled={disabled}>
            {leftTab === "props" && (
              <div className="js-settings">
                <p className="ds-hint">Drop statues, flags, signs, speakers and more anywhere on the floor, ice or stands. Speakers, drums, cannons and spotlights lift atmosphere a little; statues, trophies, banners and flags lift heritage (both capped).</p>
                <div className="as-props">
                  {PROP_KINDS.map(([k, l]) => (
                    <button key={k} type="button" className={`ds-tool ${placeKind === k && tool3d === "place" ? "is-on" : ""}`} onClick={() => { setPlaceKind(k); setTool3d("place"); go("3d"); }}>{l}</button>
                  ))}
                </div>
                <label className="ds-row ds-row--slider"><span>Turn</span><input type="range" min={-180} max={180} step={15} value={placeRot} onChange={(e) => setPlaceRot(Number(e.target.value))} /><code>{placeRot}°</code></label>
                <label className="ds-row ds-row--slider"><span>Size</span><input type="range" min={0.3} max={4} step={0.05} value={placeScale} onChange={(e) => setPlaceScale(Number(e.target.value))} /><code>{placeScale.toFixed(2)}</code></label>
                <span className="ds-label">Colour</span>{sw(placeColor || c.primary, setPlaceColor)}
                <span className="ds-label">Placed ({props3d.length}/40)</span>
                <ul className="as-proplist">
                  {props3d.map((p) => (
                    <li key={p.id} className={sel?.t === "prop" && sel.id === p.id ? "is-on" : ""}>
                      <button type="button" onClick={() => { setSel({ t: "prop", id: p.id }); setTool3d("select"); }}>{PROP_LABEL[p.kind] || p.kind}{p.text ? ` · ${p.text}` : ""}</button>
                      <button type="button" title="Delete" onClick={() => editA((x) => { x.props = (x.props || []).filter((q) => q.id !== p.id); })}>✕</button>
                    </li>
                  ))}
                </ul>
                {props3d.length ? <button type="button" className="ds-tool ds-tool--warn" onClick={() => editA((x) => { x.props = []; })}>Clear all props</button> : null}
              </div>
            )}
            {leftTab === "building" && (
              <div className="js-settings">
                {sec("Footprint", (
                  <>
                    <div className="as-fps">
                      {Object.entries(FOOTPRINTS).map(([k, f]) => (
                        <button key={k} type="button" className={a.footprint === k ? "is-on" : ""} onClick={() => setA("footprint", k)}>
                          <svg viewBox="0 0 60 30"><path d={k === "barn" ? "M4,28 L4,14 L18,8 L42,8 L56,14 L56,28 Z" : k === "urban" ? "M6,28 L10,4 L50,4 L54,28 Z" : k === "modern" ? "M2,28 Q30,-6 58,28 Z" : "M2,28 L2,16 L58,16 L58,28 Z"} fill="currentColor" /></svg>
                          <b>{f.label}</b><small>{f.blurb}</small>
                        </button>
                      ))}
                    </div>
                    <label className="ds-row ds-row--slider"><span>Capacity</span><input type="range" min={12000} max={24000} step={250} value={a.capacity} onChange={(e) => setA("capacity", Number(e.target.value))} /><code>{(a.capacity / 1000).toFixed(1)}k</code></label>
                    <span className="ds-label">Corners</span>{chips("corner_shape", ["curved", "square"])}
                  </>
                ), true)}
                {sec("Ends: design each one", (
                  <>
                    {["w", "e"].map((s) => (
                      <div key={s} className="as-end">
                        <b>{s === "w" ? "West end" : "East end"}</b>
                        {chips(`end_${s}`, ["standard", "wall", "suites", "open"], { wall: "steep wall", suites: "low + suites" })}
                        {text("Stand name", `stand_${s}`, 20, s === "w" ? "The Kop" : "Rafters End")}
                      </div>
                    ))}
                  </>
                ))}
                {sec("Balcony", (
                  <>
                    {fp.upper ? slider("Upper deck overhang", "overhang", 0, 1, 0.05, (v) => (Number(v) < 0.05 ? "none" : `${Math.round(v * 100)}%`)) : <p className="ds-hint">{fp.label} has no upper deck. Try the urban bowl or the modern arena.</p>}
                    <div className="ds-btnrow"><button type="button" className="ds-tool" onClick={() => { setCam("balcony"); go("3d"); }}>View from under the balcony</button><button type="button" className="ds-tool" onClick={() => { setCam("broadcast"); go("3d"); }}>From centre ice</button></div>
                  </>
                ))}
                {sec("Corners: give each a use", ["nw", "ne", "sw", "se"].map((k) => (
                  <div key={k} className="as-end"><b>{CORNER_LABEL[k]}</b><Chips value={(a.corners || {})[k] || "seats"} options={["seats", "tunnel", "open", "deck"]} labels={{ open: "open view", deck: "party deck" }} onPick={(v) => editA((x) => { x.corners = { ...(x.corners || {}), [k]: v }; })} /></div>
                )))}
                {sec("Seats, aisles & mosaic", (
                  <>
                    {colorRow("Seats", "seat_color")}{colorRow("Aisles & railings", "seat_accent")}
                    {slider("Sections around the bowl", "aisle_count", 8, 24, 1)}
                    <span className="ds-label">Bright central staircase</span>{chips("feature_stair", ["none", "w", "e"], { w: "west end", e: "east end" })}
                    {a.feature_stair !== "none" ? sw(a.stair_color, (v) => setA("stair_color", v)) : null}
                    <span className="ds-label">Seat mosaic (letters spelled in seats)</span>
                    <label className="ds-row"><span>Text</span><input maxLength={6} value={a.mosaic_text || ""} placeholder={(ident.abbreviation || "GO").slice(0, 3)} onChange={(e) => setA("mosaic_text", e.target.value.toUpperCase())} /></label>
                    {chips("mosaic_end", ["w", "e", "n", "s"], SPOT_LABEL)}
                    {sw(a.mosaic_color, (v) => setA("mosaic_color", v))}
                    <p className="ds-hint">Click any section on the bowl to paint it. Toggle the crowd to preview it empty and full.</p>
                  </>
                ))}
                {sec("Supporters' section", (
                  <>
                    {chips("supporters_spot", ["none", "w", "e", "n", "s"], SPOT_LABEL)}
                    {a.supporters_spot !== "none" ? <>{text("Name", "supporters_name", 24, "The Loud Crowd")}{text("Banner", "supporters_banner", 24, "OUR HOUSE")}{colorRow("Colour", "supporters_color")}</> : null}
                    <span className="ds-label">Flag bearers</span>{chips("flags_spot", ["none", "w", "e", "n", "s"], SPOT_LABEL)}
                  </>
                ))}
                {sec("Player tunnels", (
                  <>
                    <span className="ds-label">Home tunnel</span>{chips("tunnel_home", ["nw", "ne", "sw", "se", "n", "s"], { ...CORNER_LABEL, n: "far side", s: "camera side" })}
                    <span className="ds-label">Visitors</span>{chips("tunnel_away", ["nw", "ne", "sw", "se", "n", "s"], { ...CORNER_LABEL, n: "far side", s: "camera side" })}
                    <span className="ds-label">Home façade</span>{chips("tunnel_style", ["plain", "arch", "retired", "fortress"], { retired: "under retired numbers" })}
                    {sw(a.tunnel_color, (v) => setA("tunnel_color", v))}
                  </>
                ))}
                {sec("Roof & rafters", (
                  <>
                    {chips("roof", ["truss", "timber", "industrial", "modern", "open"], { truss: "steel trusses", timber: "timber arches", industrial: "low industrial", modern: "modern roof", open: "open sky" })}
                    {colorRow("Beams", "beam_color")}{slider("Beam spacing", "beam_spacing", 3, 10, 0.5)}
                  </>
                ))}
                {sec("Signature feature", (
                  <>
                    {chips("signature", ["none", "windows", "brick", "clock", "neon"], { windows: "corner windows downtown", brick: "original brick wall", clock: "old arena clock", neon: "neon name sign" })}
                    <p className="ds-hint">A landmark fans recognise from the broadcast. Brick and the old clock count as heritage.</p>
                  </>
                ))}
              </div>
            )}
            {leftTab === "ice" && (
              <div className="js-settings">
                {sec("Centre ice", (<>{chips("ice_logo", ["crest", "wordmark", "anniversary", "twin", "ring", "none"], { twin: "two facing", ring: "circle wordmark" })}{slider("Size", "ice_logo_scale", 0.5, 1.6, 0.05)}</>), true)}
                {sec("Red line & ice", (
                  <>
                    {chips("redline_motif", ["none", "diamonds", "initials", "leaves", "stars", "dots"], { leaves: "maple leaves" })}
                    {colorRow("Red lines", "center_line")}{colorRow("Ice tone", "ice_tint")}{slider("Fresh sheen", "ice_sheen", 0, 1, 0.05)}
                    <span className="ds-label">Preview the sheet</span><Chips value={wear} options={["opening", "late", "fresh"]} labels={{ opening: "opening faceoff", late: "late period", fresh: "after a resurface" }} onPick={(v) => { setWear(v); go("ice"); }} />
                  </>
                ))}
                {sec("Neutral zone & circles", (<>{check("Neutral-zone lettering", "nz_marks")}{a.nz_marks ? text("Lettering", "nz_text", 16, String(ident.city || "").toUpperCase()) : null}<span className="ds-label">Faceoff circles</span>{chips("circle_detail", ["none", "ring", "heritage"])}</>))}
                {sec("Boards", (
                  <>
                    {colorRow("Cap rail", "rail_color")}{colorRow("Kickplate", "kick_color")}{colorRow("Gate trim", "gate_color")}
                    <span className="ds-label">Sponsors ({(a.board_ads || []).filter((x) => x.name).length}/12): click a segment on the Ice view</span>
                    <div className="ds-btnrow">
                      <button type="button" className="ds-tool" onClick={() => { setA("board_ads", arenaSuggestedAds(ident.city)); go("ice"); }}>Fill with local businesses</button>
                      <button type="button" className="ds-tool ds-tool--warn" onClick={() => setA("board_ads", [])}>Clear boards</button>
                    </div>
                  </>
                ))}
                {sec("Glass, benches & resurfacer", (
                  <>
                    <span className="ds-label">Stanchions</span>{chips("stanchion", ["seamless", "classic"])}
                    {colorRow("Padding", "pad_color")}{colorRow("Glass tint", "glass_tint")}
                    {colorRow("Bench fascia", "bench_color")}{colorRow("Bench seats", "bench_seat")}{check("Wordmark on the benches", "bench_wordmark")}
                    {colorRow("Resurfacer livery", "zamboni_color")}{text("Resurfacer sponsor", "zamboni_sponsor", 18, "Pond Dairy")}
                    <div className="ds-btnrow"><button type="button" className="ds-tool" onClick={() => { setEmpty(true); setCam("broadcast"); go("3d"); }}>See it at intermission</button></div>
                  </>
                ))}
              </div>
            )}
            {leftTab === "show" && (
              <div className="js-settings">
                {sec("Scoreboard", (
                  <>
                    {chips("board", ["vintage", "cube", "curved", "none"], { vintage: "4-sided clock", cube: "video cube", curved: "curved display" })}
                    {colorRow("Frame", "board_frame")}{colorRow("Lower ring", "board_ring")}{slider("Hanging height", "board_height", 0, 1, 0.05)}
                    <span className="ds-label">Face layout</span>{chips("board_face", ["classic", "modern", "stats"])}
                    <div className="ds-btnrow"><button type="button" className="ds-tool" onClick={() => go("board")}>Open the face editor</button></div>
                  </>
                ), true)}
                {sec("Ribbon boards", (<>{colorRow("Ribbon colour", "ribbon_color")}<span className="ds-label">Lower ribbon</span>{chips("ribbon_lower", ["score", "sponsor", "intro", "prompt"], { prompt: "crowd prompt" })}<span className="ds-label">Upper fascia</span>{chips("ribbon_ends", ["score", "sponsor", "intro", "prompt"], { prompt: "crowd prompt" })}</>))}
                {sec("Goal light & celebration", (
                  <>
                    {chips("goal_light", ["beacon", "lamp", "halo"], { beacon: "rotating beacon", lamp: "classic red lamp", halo: "custom halo" })}
                    {sw(a.goal_light_color, (v) => setA("goal_light_color", v))}
                    <span className="ds-label">Lighting cue</span>{chips("goal_cue", ["strobe", "sweep", "team"], { team: "team colours" })}
                    <div className="ds-btnrow"><button type="button" className="ds-unveil" onClick={() => play("goal")}>Play a home goal</button></div>
                  </>
                ))}
                {sec("Lighting zones", (
                  <>
                    {slider("Ice", "light_ice", 0, 100, 1)}{slider("Lower bowl", "light_lower", 0, 100, 1)}{slider("Upper deck", "light_upper", 0, 100, 1)}
                    {slider("Rafters", "light_rafters", 0, 100, 1)}{slider("Entrances", "light_entry", 0, 100, 1)}
                    <div className="ds-btnrow">
                      <button type="button" className="ds-tool" onClick={() => editA((x) => Object.assign(x, { light_ice: 96, light_lower: 28, light_upper: 18, light_rafters: 20, lights: "show" }))}>Dark bowl</button>
                      <button type="button" className="ds-tool" onClick={() => editA((x) => Object.assign(x, { light_ice: 90, light_lower: 75, light_upper: 70, light_rafters: 50, lights: "cool" }))}>Bright house</button>
                      <button type="button" className="ds-tool" onClick={() => editA((x) => Object.assign(x, { light_ice: 80, light_lower: 55, light_upper: 45, light_rafters: 60, lights: "warm" }))}>Warm barn</button>
                    </div>
                    <span className="ds-label">Tone</span>{chips("lights", ["show", "warm", "cool"])}
                  </>
                ))}
                {sec("Pregame sequence", (
                  <>
                    <ol className="as-cues">
                      {(a.pregame?.length ? a.pregame : []).map((s, i) => (
                        <li key={`${s}-${i}`}><span>{i + 1}. {CUE_LABEL[s]}</span>
                          <button type="button" className="ds-mini" disabled={i === 0} onClick={() => editA((x) => { const p = [...x.pregame]; [p[i - 1], p[i]] = [p[i], p[i - 1]]; x.pregame = p; })}>↑</button>
                          <button type="button" className="ds-mini is-warn" onClick={() => editA((x) => { x.pregame = x.pregame.filter((_, j) => j !== i); })}>×</button>
                        </li>
                      ))}
                    </ol>
                    <div className="ds-btnrow">{(options?.arena_cue_steps || Object.keys(CUE_LABEL)).filter((s) => !(a.pregame || []).includes(s)).map((s) => <button key={s} type="button" className="ds-tool" disabled={(a.pregame || []).length >= 6} onClick={() => editA((x) => { x.pregame = [...(x.pregame || []), s]; })}>+ {CUE_LABEL[s]}</button>)}</div>
                    <span className="ds-label">Ice projection</span>{chips("projection", ["crest", "history", "path", "none"], { crest: "expanding crest", history: "team history", path: "path from the tunnel" })}
                    <div className="ds-btnrow"><button type="button" className="ds-unveil" onClick={() => { setCam("fan"); play("pregame"); }}>Play from a fan's seat</button></div>
                  </>
                ))}
                {sec("Power play & penalty kill", (
                  <>
                    {text("Power-play message", "pp_text", 20, "POWER PLAY")}{colorRow("Power-play lighting", "pp_color")}{text("Penalty-kill message", "pk_text", 20, "KILL IT!")}
                    <div className="ds-btnrow"><button type="button" className="ds-tool" onClick={() => play("pp")}>Play power play</button><button type="button" className="ds-tool" onClick={() => play("pk")}>Play penalty kill</button></div>
                  </>
                ))}
                {sec("Broadcast camera", (
                  <>
                    {slider("Camera height", "cam_height", 0, 1, 0.05)}{slider("Camera distance", "cam_angle", 0, 1, 0.05)}
                    <p className="ds-hint">Check that the centre logo, the supporters' section and your landmark show up in the normal game view.</p>
                  </>
                ))}
              </div>
            )}
            {leftTab === "history" && (
              <div className="js-settings">
                {sec("Banners in the rafters", (
                  <>
                    <p className="ds-hint">{(history?.summary?.championships || []).length ? `Titles in this save: ${(history.summary.championships || []).join(", ")}. They hang over the west end.` : "No titles in this save yet: a banner spot waits over the west end."}</p>
                    {chips("banner_style", ["classic", "pennant", "modern"])}{colorRow("Banner", "banner_color")}{colorRow("Lettering", "banner_text_color")}
                    <span className="ds-label">Retired numbers ({Object.keys(history?.retired_numbers || {}).length})</span>
                    {chips("retired_display", ["banner", "sweater", "wall"], { sweater: "hanging sweater", wall: "illuminated wall" })}
                  </>
                ), true)}
                {sec("Statue", (
                  <>
                    <label className="ds-row"><span>Who</span><input list="as-names" maxLength={24} value={a.statue_name || ""} placeholder="Franchise legend" onChange={(e) => setA("statue_name", e.target.value)} /></label>
                    <datalist id="as-names">{names.map((n) => <option key={n} value={n} />)}</datalist>
                    {chips("statue_pose", ["cup", "shot", "salute"], { cup: "raising the cup", shot: "the shot", salute: "stick salute" })}
                    {chips("statue_base", ["granite", "bronze", "brick"])}{chips("statue_spot", ["gate", "plaza"], { gate: "main gate", plaza: "on the plaza" })}
                  </>
                ))}
                {sec("Hall of honour & mural", (<>{check("Hall of honour on the concourse", "hall_of_honour")}{check("Franchise timeline mural (with your jersey eras)", "mural")}<div className="ds-btnrow"><button type="button" className="ds-tool" onClick={() => go("inside")}>Walk the concourse</button></div></>))}
                {sec("Named spaces", (
                  <>
                    {(a.gates || ["", "", "", ""]).map((g, i) => <label key={i} className="ds-row"><span>Gate {i + 1}</span><input maxLength={20} list="as-names" value={g || ""} onChange={(e) => editA((x) => { const gs = [...(x.gates || ["", "", "", ""])]; gs[i] = e.target.value; x.gates = gs; })} /></label>)}
                    {text("Concourse", "concourse", 20, "Heritage Hall")}{text("Lounge", "lounge", 20, "The '94 Club")}
                  </>
                ))}
                {sec("Materials, façade & plaza", (
                  <>
                    <span className="ds-label">Exterior</span>{chips("mat_exterior", ["brick", "concrete", "sandstone", "timber", "glass", "steel"])}
                    <span className="ds-label">Concourse</span>{chips("mat_concourse", ["brick", "concrete", "sandstone", "timber", "glass", "steel"])}
                    <span className="ds-label">Front elevation</span>{chips("facade_style", ["brick", "glass", "deco", "modern"], { deco: "art deco" })}
                    <span className="ds-label">Lettering</span>{chips("lettering", ["block", "script", "neon"])}
                    {text("Marquee", "marquee_text", 24, "TONIGHT · HOCKEY")}{colorRow("Marquee lights", "marquee_color")}
                    <span className="ds-label">Plaza</span>
                    <div className="ds-btnrow">{(options?.arena_plaza || ["screen", "store", "rink", "statue", "firepit"]).map((p) => <button key={p} type="button" className={`ds-tool ${(a.plaza || []).includes(p) ? "is-on" : ""}`} onClick={() => editA((x) => { const s = new Set(x.plaza || []); if (s.has(p)) s.delete(p); else s.add(p); x.plaza = [...s]; })}>{{ screen: "Big screen", store: "Team store", rink: "Skating rink", statue: "Statue spot", firepit: "Fire pit" }[p]}</button>)}</div>
                    <div className="ds-btnrow"><button type="button" className="ds-tool" onClick={() => go("outside")}>See it on a winter night</button></div>
                  </>
                ))}
                {sec("Home dressing room", (<>{text("Motto on the wall", "motto", 40, "Earn the crest every shift")}{check("Crest on the floor", "floor_crest")}{check("Captain's corner", "captain_corner")}{colorRow("Stalls", "stall_color")}</>))}
              </div>
            )}
            {leftTab === "fans" && (
              <div className="js-settings">
                {sec("Crowd colours", (
                  <>
                    {slider("Home colours", "crowd_home", 0, 100, 1, (v) => `${Math.round(v)}%`)}
                    {slider("Throwbacks", "crowd_throwback", 0, 100 - Number(a.crowd_home || 0), 1, (v) => `${Math.round(v)}%`)}
                    <p className="ds-hint">Neutral colours fill the rest ({Math.max(0, 100 - Number(a.crowd_home || 0) - Number(a.crowd_throwback || 0))}%).</p>
                  </>
                ), true)}
                {sec("Rail banners & fan signs", (
                  <>
                    {[0, 1, 2, 3, 4, 5].map((i) => <label key={i} className="ds-row"><span>Sign {i + 1}</span><input list="as-names" maxLength={20} value={(a.rail_banners || [])[i] || ""} onChange={(e) => editA((x) => { const r = [...(x.rail_banners || [])]; while (r.length <= i) r.push(""); r[i] = e.target.value; x.rail_banners = r; })} /></label>)}
                    <p className="ds-hint">Use player names, nicknames or numbers. Retire a sign by clearing it when its player leaves.</p>
                  </>
                ))}
                {sec("Playoff transformation", (
                  <>
                    {colorRow("Towels", "towel_color")}
                    <label className="ds-row"><span>Slogan</span><input maxLength={20} value={(base.events?.playoffs || {}).slogan || ""} placeholder="FLY TOGETHER" onChange={(e) => editA((x) => { x.events = { ...(x.events || {}), playoffs: { ...(x.events?.playoffs || {}), slogan: e.target.value } }; })} /></label>
                    <label className="ds-row"><span>Seat mosaic</span><input maxLength={6} value={(base.events?.playoffs || {}).mosaic || ""} placeholder="WIN" onChange={(e) => editA((x) => { x.events = { ...(x.events || {}), playoffs: { ...(x.events?.playoffs || {}), mosaic: e.target.value.toUpperCase() } }; })} /></label>
                    <div className="ds-btnrow"><button type="button" className="ds-tool" onClick={() => { setEvent("playoffs"); go("3d"); }}>Preview a playoff night</button></div>
                  </>
                ))}
                {sec("Rivalry night", (
                  <>
                    <label className="ds-row"><span>Opponent</span><input list="as-rivals" maxLength={30} value={(base.events?.rivalry || {}).opponent || ""} onChange={(e) => editA((x) => { x.events = { ...(x.events || {}), rivalry: { ...(x.events?.rivalry || {}), opponent: e.target.value } }; })} /></label>
                    <datalist id="as-rivals">{(history?.rivals || []).map((r) => <option key={r.name} value={r.name} />)}</datalist>
                    {(history?.rivals || []).length ? <p className="ds-hint">Rivals in this save: {history.rivals.map((r) => r.name).join(", ")}.</p> : null}
                    <label className="ds-row"><span>Banner</span><input maxLength={24} value={(base.events?.rivalry || {}).banner || ""} onChange={(e) => editA((x) => { x.events = { ...(x.events || {}), rivalry: { ...(x.events?.rivalry || {}), banner: e.target.value } }; })} /></label>
                    <div className="ds-btnrow"><button type="button" className="ds-tool" onClick={() => { setEvent("rivalry"); go("3d"); }}>Preview rivalry night</button></div>
                  </>
                ))}
                {sec("Tournament conversion", (
                  <>
                    <label className="ds-row"><span>Event</span><input maxLength={24} value={(base.events?.tournament || {}).name || ""} placeholder="World Juniors" onChange={(e) => editA((x) => { x.events = { ...(x.events || {}), tournament: { ...(x.events?.tournament || {}), name: e.target.value } }; })} /></label>
                    <label className="ds-row"><span>Flags</span><input maxLength={60} value={((base.events?.tournament || {}).flags || []).join(", ")} placeholder="CAN, USA, SWE, FIN" onChange={(e) => editA((x) => { x.events = { ...(x.events || {}), tournament: { ...(x.events?.tournament || {}), flags: e.target.value.split(",").map((f) => f.trim()).filter(Boolean).slice(0, 10) } }; })} /></label>
                    <p className="ds-hint">Neutral ice, event boards, national flags and tournament ribbons. Saved as its own layout.</p>
                    <div className="ds-btnrow"><button type="button" className="ds-tool" onClick={() => { setEvent("tournament"); go("3d"); }}>Preview the conversion</button></div>
                  </>
                ))}
                {sec("Ceremony layout", (
                  <>
                    <Chips value={(base.events?.ceremony || {}).kind || "retirement"} options={["retirement", "anniversary", "championship"]} onPick={(v) => editA((x) => { x.events = { ...(x.events || {}), ceremony: { ...(x.events?.ceremony || {}), kind: v } }; })} />
                    <label className="ds-row"><span>Honouree</span><input list="as-names" maxLength={24} value={(base.events?.ceremony || {}).honoree || ""} onChange={(e) => editA((x) => { x.events = { ...(x.events || {}), ceremony: { ...(x.events?.ceremony || {}), honoree: e.target.value } }; })} /></label>
                    <div className="ds-btnrow"><button type="button" className="ds-tool" onClick={() => { setEvent("ceremony"); setCam("broadcast"); go("3d"); }}>Preview the ceremony</button></div>
                  </>
                ))}
                {sec("Arena eras & renovations", (
                  <>
                    <p className="ds-hint">Save this building as an era before you renovate. Revisit it later for a throwback night, or restore it.</p>
                    <label className="ds-row"><span>Label</span><input maxLength={24} value={eraLabel} placeholder={`${base.name} ${new Date().getFullYear()}`} onChange={(e) => setEraLabel(e.target.value)} /></label>
                    <div className="ds-btnrow"><button type="button" className="ds-tool" disabled={(base.eras || []).length >= 4} onClick={eraSave}>Save this building as an era</button></div>
                    <ol className="as-cues">{(base.eras || []).map((e, i) => <li key={i}><span>{e.label}</span><button type="button" className="ds-mini" onClick={() => setEvent(`era:${i}`)}>View</button><button type="button" className="ds-mini is-warn" onClick={() => editA((x) => { x.eras = x.eras.filter((_, j) => j !== i); })}>×</button></li>)}</ol>
                  </>
                ))}
              </div>
            )}
          </fieldset>
        </aside>

        <div className="js-canvas">
          <div className="js-ctools">
            <div className="ds-btnrow as-views">
              {[["bowl", "Bowl"], ["ice", "Ice"], ["3d", "3D"], ["board", "Scoreboard"], ["outside", "Outside"], ["inside", "Inside"]].map(([k, l]) => <button key={k} type="button" className={`ds-tool ${view === k ? "is-on" : ""}`} onClick={() => go(k)}>{l}</button>)}
            </div>
            <div className="ds-btnrow">
              {view === "bowl" ? (<>
                <Chips value={tier} options={["both", "L", "U"]} labels={{ both: "both decks", L: "lower", U: "upper" }} onPick={setTier} />
                <button type="button" className={`ds-tool ${showCrowd ? "is-on" : ""}`} onClick={() => setShowCrowd(!showCrowd)}>{showCrowd ? "Full house" : "Empty seats"}</button>
              </>) : null}
              {view === "ice" ? <Chips value={wear} options={["opening", "late", "fresh"]} labels={{ opening: "opening faceoff", late: "late period", fresh: "after resurface" }} onPick={setWear} /> : null}
              {view === "board" ? (<>
                <button type="button" className={`ds-tool ${face.pp1 ? "is-on" : ""}`} onClick={() => setFace({ ...face, pp1: !face.pp1, pp2: false })}>Power play</button>
                <button type="button" className={`ds-tool ${face.pp2 ? "is-on" : ""}`} onClick={() => setFace({ ...face, pp2: !face.pp2, pp1: false })}>Two-man advantage</button>
                <button type="button" className={`ds-tool ${face.goal ? "is-on" : ""}`} onClick={() => setFace({ ...face, goal: !face.goal })}>Goal</button>
              </>) : null}
              {view === "3d" ? (<>
                <select className="js-input as-cam" value={cam} onChange={(e) => setCam(e.target.value)} aria-label="Camera">
                  {[["broadcast", "Broadcast camera"], ["overhead", "Overhead"], ["ice", "Ice level"], ["net", "Behind the net"], ["balcony", "Under the balcony"], ["supporters", "Supporters' section"], ["fan", "A fan's seat"], ["rafters", "Rafters"]].map(([k, l]) => <option key={k} value={k}>{l}</option>)}
                </select>
                <button type="button" className={`ds-tool ${empty ? "is-on" : ""}`} onClick={() => setEmpty(!empty)}>{empty ? "Intermission" : "Game night"}</button>
                <button type="button" className="ds-tool" onClick={() => play("pregame")}>Pregame</button>
                <button type="button" className="ds-tool" onClick={() => play("goal")}>Goal</button>
                <button type="button" className="ds-tool" onClick={() => play("pp")}>Power play</button>
              </>) : null}
            </div>
          </div>
          <div className="js-stage as-stage" ref={stageRef}>
            {view === "bowl" ? <BowlPlan a={a} layout={layout} colors={seatCols} crowd={crowdCols} sel={sel} onPick={setSel} showCrowd={showCrowd} tier={tier} /> : null}
            {view === "ice" ? <IcePlan a={a} ident={ident} crest={crest} logo={logo} wear={wear} sel={sel} onPick={setSel} ev={ev} /> : null}
            {view === "board" ? <div className="as-board"><ScoreFace a={a} ident={ident} state={face} /><p className="ds-hint">Check both penalty timers on a two-man advantage, and that the clock stays readable.</p></div> : null}
            {view === "outside" ? <FacadeView a={a} ident={ident} crest={crest} logo={logo} /> : null}
            {view === "inside" ? <InsideView a={a} ident={ident} crest={crest} logo={logo} history={history} preview={preview} /> : null}
            {view === "3d" ? (
              <div className={`ds-3d ${pixel ? "is-pixel" : ""}`}>
                <Stage3D camera={{ position: [0, 18, 34], fov: 42 }}>
                  <ArenaBuilding ident={ident} a={a} crest={crest} logo={logo} layout={layout} seatCols={seatCols} crowdCols={crowdCols} iceImg={iceImg}
                    history={history} ev={ev} cue={cue} camPreset={cam} empty={empty} autoRotate={spin && !cue && tool3d === "select"} tools={tools3d} />
                </Stage3D>
                {cue ? <div className="ds-3d__pick">{cue.kind === "pregame" ? "Pregame" : cue.kind === "goal" ? "Home goal!" : cue.kind === "pp" ? "Power play" : "Penalty kill"} · {cue.t ? cue.t.toFixed(1) : "0.0"}s</div> : null}
                <div className="as-3dtools">
                  {[["select", "Click to edit"], ["place", "Place props"], ["walk", "Walk through"]].map(([k, l]) => (
                    <button key={k} type="button" className={`ds-tool ${tool3d === k ? "is-on" : ""}`} disabled={k !== "walk" && !tools3d} onClick={() => { setTool3d(k); if (k === "place") setLeftTab("props"); }}>{l}</button>
                  ))}
                  {tool3d === "walk" ? (
                    <select className="js-input" value={walkSpawn} onChange={(e) => setWalkSpawn(e.target.value)} aria-label="Start from">
                      {WALK_SPAWNS.map(([k, l]) => <option key={k} value={k}>{l}</option>)}
                    </select>
                  ) : null}
                  {tool3d !== "walk" ? (
                    <>
                      <label className="as-3dtools__lab">Grid
                        <select className="js-input" value={grid3d} onChange={(e) => setGrid3d(Number(e.target.value))}>{[0, 0.25, 0.5, 1, 2].map((g) => <option key={g} value={g}>{g ? `${Math.round(g * UNIT_FT * 10) / 10} ft` : "off"}</option>)}</select>
                      </label>
                      <span className="as-3dtools__lab">Axis</span>
                      {[["free", "Free"], ["x", "X only"], ["z", "Z only"]].map(([k, l]) => <button key={k} type="button" className={`ds-tool ${lock3d === k ? "is-on" : ""}`} onClick={() => setLock3d(k)}>{l}</button>)}
                    </>
                  ) : null}
                </div>
                <div className="as-3dhint">{tool3d === "walk" ? "WASD or arrows to walk, Shift to run, Q/E or drag to look. You climb the stands a row at a time."
                  : tool3d === "place" ? `Placing a ${PROP_LABEL[placeKind] || placeKind}: move over the floor, ice or stands and click to drop it. R turns it 15°.`
                    : "Click any part of the building to edit it. Pick a prop, then drag it to move (the grid and axis lock apply)."}</div>
              </div>
            ) : null}
            {view === "3d" ? (
              <div className="ds-offscreen" aria-hidden="true" ref={iceRef}>
                <IcePlan a={a} ident={ident} crest={crest} logo={null} wear={wear} ev={ev} iceOnly />
              </div>
            ) : null}
          </div>
        </div>

        <aside className="js-right">{right()}</aside>
      </div>
    </div>
  );
}

// ------------------------------------------------------------------ studio
export default function DesignStudio({
  ident, options, canEdit, edit, onUndo, onRedo, canUndo, canRedo, logo, preview, setPreview,
  initialSlot, initialMode, outdoorGames, onUnveil, saving, dirtyCount, clubLook, brand, titles = 0, versions = [], history = {},
}) {
  const [mode, setMode] = useState(initialMode || "jersey");
  const [dim, setDim] = useState("2d");
  const [slot, setSlot] = useState(initialSlot || "home");
  const [grid, setGrid] = useState(true);
  const [spin, setSpin] = useState(false);
  const [pixel, setPixel] = useState(false);
  const [showOutdoor, setShowOutdoor] = useState(OUTDOOR.has(initialSlot));
  const stageRef = useRef(null);
  const [bannerSvg, setBannerSvg] = useState(null);
  const bannerRef = useCallback((el) => setBannerSvg(el ? el.querySelector("svg") : null), []);

  useEffect(() => {
    if (initialSlot) {
      setSlot(initialSlot);
      setMode(initialMode || "jersey");
      setShowOutdoor(OUTDOOR.has(initialSlot));
    }
  }, [initialSlot, initialMode]);

  const crest = ident.use_custom_crest ? ident.crest : null;
  const u = ident.uniforms?.[slot] || null;
  const arena = arenaOf(ident);
  const bannerKey = JSON.stringify([u, crest, preview]);
  const bannerImg = useSvgImage(bannerSvg, bannerKey);
  const myGame = (outdoorGames?.events || []).find((e) => e.user_involved);
  const showcaseSlot = OUTDOOR.has(slot) && u ? slot : "home";
  const showU = ident.uniforms?.[showcaseSlot] || ident.uniforms.home;
  const outdoorScene = mode === "showcase" && showOutdoor;
  const is3D = mode === "showcase" || mode === "locker" || dim === "3d";
  const hits = new Set(((brand?.brand?.rating?.creativity?.elements) || []).filter((h) => h.pts > 0).map((h) => h.key));

  const exportPng = async () => {
    const root = stageRef.current;
    if (!root) return;
    const a = document.createElement("a");
    a.download = `${(ident.abbreviation || "club").toLowerCase()}-${mode}-${slot}.png`;
    const gl = root.querySelector("canvas");
    if (is3D && gl) {
      a.href = gl.toDataURL("image/png");
      a.click();
      return;
    }
    const svgs = [...root.querySelectorAll("svg.ds-jersey, svg.ds-arena-plan, .lh-crest-stage > svg")];
    if (!svgs.length) return;
    const imgs = await Promise.all(svgs.map((el) => new Promise((res) => {
      const im = new Image();
      im.onload = () => res(im);
      im.onerror = () => res(null);
      im.src = URL.createObjectURL(new Blob([new XMLSerializer().serializeToString(el)], { type: "image/svg+xml" }));
    })));
    const ok = imgs.filter(Boolean);
    const cell = 800;
    const cv = document.createElement("canvas");
    cv.width = cell * ok.length;
    cv.height = cell;
    const ctx = cv.getContext("2d");
    ctx.fillStyle = "#fff8ea";
    ctx.fillRect(0, 0, cv.width, cv.height);
    ok.forEach((im, i) => {
      const r = Math.min(cell / (im.width || cell), cell / (im.height || cell));
      const w = (im.width || cell) * r;
      const h = (im.height || cell) * r;
      ctx.drawImage(im, i * cell + (cell - w) / 2, (cell - h) / 2, w, h);
    });
    a.href = cv.toDataURL("image/png");
    a.click();
  };

  const unveilSlots = mode === "arena" ? [] : mode === "logo" ? ["home", "away"] : [slot === "away" ? "away" : slot, ...(slot === "home" ? ["away"] : [])];
  const occasion = OUTDOOR.has(slot) ? `${SLOT_META[slot].label} jersey` : mode === "arena" ? "arena redesign" : mode === "logo" ? "new logo" : "new jerseys";

  return (
    <section className={`ds-root ${grid ? "has-grid" : ""}`}>
      <header className="ds-toolbar">
        <div className="ds-toolbar__group" role="tablist" aria-label="Design mode">
          {[["jersey", "Jersey", "stick"], ["locker", "Locker", "heart"], ["logo", "Logo", "crown"], ["arena", "Arena", "pin"], ["showcase", "Showcase", "star"]].map(([k, label, icon]) => (
            <button key={k} type="button" className={`ds-tool ${mode === k ? "is-on" : ""}`} onClick={() => setMode(k)}><Px k={icon} />{label}</button>
          ))}
        </div>
        <div className="ds-toolbar__group ds-dim">
          <button type="button" className={`ds-tool ${!is3D ? "is-on" : ""}`} disabled={mode === "showcase" || mode === "locker"} onClick={() => setDim("2d")}>2D</button>
          <button type="button" className={`ds-tool ${is3D ? "is-on" : ""}`} onClick={() => setDim("3d")}>3D</button>
          <button type="button" className={`ds-tool ${spin ? "is-on" : ""}`} disabled={!is3D} onClick={() => setSpin(!spin)} title="Turntable">Spin</button>
          <button type="button" className={`ds-tool ${pixel ? "is-on" : ""}`} disabled={!is3D} onClick={() => setPixel(!pixel)} title="Retro pixel render">Pixel</button>
        </div>
        <div className="ds-toolbar__group">
          <button type="button" className={`ds-tool ds-tool--icon ${grid ? "is-on" : ""}`} onClick={() => setGrid(!grid)} title="Grid">#</button>
          <button type="button" className="ds-tool ds-tool--icon" onClick={onUndo} disabled={!canUndo} title="Undo">↶</button>
          <button type="button" className="ds-tool ds-tool--icon" onClick={onRedo} disabled={!canRedo} title="Redo">↷</button>
          <button type="button" className="ds-tool" onClick={exportPng}><Px k="mail" />PNG</button>
          <button type="button" className="ds-unveil" disabled={!canEdit || saving || !dirtyCount} onClick={() => onUnveil?.({ slots: unveilSlots, occasion })}>
            <Px k="trophy" />{saving ? "Applying…" : `Apply to the franchise${dirtyCount ? ` (${dirtyCount})` : ""}`}
          </button>
        </div>
      </header>

      {mode !== "jersey" && mode !== "arena" ? <p className="ds-live">
        {dirtyCount
          ? `${dirtyCount} change${dirtyCount === 1 ? " is" : "s are"} still a draft. Apply writes them into this season.`
          : clubLook?.grade
            ? `Live look ${clubLook.grade}: ${Number(clubLook.home_edge) >= 0 ? "+" : ""}${Number(clubLook.home_edge).toFixed(2)} goals a home game, ${((Number(clubLook.gate_mult) - 1) * 100).toFixed(1)}% on the gate.`
            : "Apply a look and it changes home ice, attendance and merch for the rest of the season."}
        {" "}A louder barn and a cleaner sweater raise the home edge. A muddy one costs you. The crest replaces the stock logo on the hub.
        {brand?.brand ? (
          <b className="ds-live__merch">
            {" "}Jersey sales {dirtyCount ? "with this draft" : "this season"}: {money(brand.brand.total_m)}
            {dirtyCount && Number.isFinite(Number(brand.delta_vs_live_m)) ? ` (${Number(brand.delta_vs_live_m) >= 0 ? "+" : ""}${Number(brand.delta_vs_live_m).toFixed(1)}M vs live)` : ""}
            {" "}· look {brand.brand.rating?.grade} {brand.brand.rating?.score}/100
          </b>
        ) : null}
      </p> : null}
      {mode === "jersey" ? (
        <JerseyStudio ident={ident} options={options} canEdit={canEdit} edit={edit} slot={slot} setSlot={setSlot} crest={crest} logo={logo}
          preview={preview} setPreview={setPreview} is3D={is3D} spin={spin} pixel={pixel} stageRef={stageRef} myGame={myGame}
          hits={brand?.brand ? hits : null} titles={titles} versions={versions} onLocker={() => setMode("locker")} />
      ) : mode === "arena" ? (
        <ArenaStudio ident={ident} options={options} canEdit={canEdit} edit={edit} crest={crest} logo={logo} preview={preview}
          dim={dim} setDim={setDim} pixel={pixel} spin={spin} stageRef={stageRef} brand={brand} history={history} />
      ) : (
      <div className="ds-body">
        <aside className="ds-side">
          {myGame && OUTDOOR.has(myGame.key) && myGame.status !== "final" ? (
            <div className="ds-panel ds-panel--request">
              <h4><Px k="snow" />League request: {myGame.title} jersey</h4>
              <p className="ds-hint">
                You play {myGame.away?.abbr} @ {myGame.home?.abbr} on {myGame.iso}. The league wants a one-off {myGame.title} jersey.
              </p>
              <ol className="ds-steps">
                <li>Pick <b>{myGame.title}</b> under Jersey set (tagged "You're in it").</li>
                <li>If it's empty, press <b>Start this jersey</b> (throwback template in your colours).</li>
                <li>Paint it, then press <b>Apply to the franchise</b>.</li>
              </ol>
              {slot !== myGame.key || mode !== "jersey" ? (
                <button type="button" className="ds-unveil" onClick={() => { setMode("jersey"); setSlot(myGame.key); setShowOutdoor(true); }}>
                  Open the {myGame.title} jersey
                </button>
              ) : (
                <p className="ds-hint"><b>{ident.uniforms?.[myGame.key] ? "Editing it now." : "Press Start this jersey below."}</b></p>
              )}
            </div>
          ) : null}
          <div className="ds-panel">
            <h4><Px k="crown" />Club</h4>
            <label className="ds-row"><span>Name</span><input maxLength={40} value={ident.name || ""} onChange={(e) => edit((d) => { d.name = e.target.value; })} /></label>
            <label className="ds-row"><span>City</span><input maxLength={28} value={ident.city || ""} onChange={(e) => edit((d) => { d.city = e.target.value; })} /></label>
            <label className="ds-row"><span>Nickname</span><input maxLength={24} value={ident.nickname || ""} onChange={(e) => edit((d) => { d.nickname = e.target.value; })} /></label>
            <label className="ds-row"><span>Abbr</span><input maxLength={4} value={ident.abbreviation || ""} onChange={(e) => edit((d) => { d.abbreviation = e.target.value.toUpperCase().replace(/[^A-Z]/g, "").slice(0, 4); })} /></label>
            {[["primary", "Primary"], ["secondary", "Secondary"], ["accent", "Accent"], ["neutral", "Neutral"]].map(([k, label]) => (
              <label key={k} className="ds-row ds-row--color"><span>{label}</span>
                <input type="color" value={ident.colors?.[k] || "#000000"} onChange={(e) => edit((d) => { d.colors = { ...d.colors, [k]: e.target.value.toUpperCase() }; })} />
              </label>
            ))}
            <button type="button" className="ds-tool" disabled={!canEdit} onClick={() => edit((d) => {
              const c = d.colors || {};
              const home = { ...(d.uniforms?.home || {}), body: c.primary, sleeve: c.primary, shoulder: c.secondary, stripe_color: c.accent, number_color: c.neutral, name_color: c.neutral };
              d.uniforms = { ...d.uniforms, home };
            })}>Paint the home jersey from these colours</button>
          </div>
          {brand?.brand ? (
            <div className="ds-panel ds-panel--merch">
              <h4><Px k="trophy" />Team store</h4>
              <div className="ds-merch">
                <span className={`ds-grade ds-grade--${brand.brand.rating?.grade || "C"}`}>{brand.brand.rating?.grade || "C"}</span>
                <div>
                  <b>{money(brand.brand.total_m)}</b>
                  <small>jersey &amp; merch · revenue {Number(brand.brand.revenue_delta_m) >= 0 ? "+" : ""}{Number(brand.brand.revenue_delta_m || 0).toFixed(1)}M</small>
                </div>
              </div>
              <ul className="ds-tips">
                {CREATIVE_TIPS.map(([k, label]) => <li key={k} className={hits.has(k) ? "is-done" : ""}>{label}</li>)}
              </ul>
              <p className="ds-hint">Every lit tip sells more sweaters, lifts the fan baseline and makes free agents want to wear it.</p>
            </div>
          ) : null}
          {(mode === "jersey" || mode === "showcase" || mode === "locker") && (
            <div className="ds-panel">
              <h4><Px k="stick" />Jersey set</h4>
              <div className="ds-slots">
                {SLOTS.map((k) => {
                  const has = !!ident.uniforms?.[k];
                  const picked = myGame && myGame.key === k;
                  return (
                    <button key={k} type="button" className={`ds-slot ${slot === k ? "is-on" : ""} ${has ? "" : "is-empty"} ${picked ? "is-picked" : ""}`} onClick={() => { setSlot(k); if (OUTDOOR.has(k)) setShowOutdoor(true); }}>
                      <span className="ds-slot__sw" style={{ background: has ? ident.uniforms[k].body : "transparent" }} />
                      <b>{SLOT_META[k].label}</b>
                      {picked ? <em>You're in it</em> : SLOT_META[k].tag ? <em>{SLOT_META[k].tag}</em> : null}
                    </button>
                  );
                })}
              </div>
            </div>
          )}

          {mode === "logo" && (
            <div className="ds-panel">
              <h4><Px k="crown" />Logo</h4>
              <label className="ds-check"><input type="checkbox" checked={!!ident.use_custom_crest} onChange={(e) => edit((d) => { d.use_custom_crest = e.target.checked; })} /><span>Use this logo everywhere, including the hub</span></label>
              <p className="ds-hint">Turn that on, then Apply. Until you do, the game keeps the stock NHL crest. Layers: shape, symbol, stripe, initials. 3D spins the badge.</p>
              <div className="ds-logo-mini">
                {SLOTS.filter((k) => ident.uniforms?.[k]).map((k) => (
                  <div key={k} className="ds-logo-mini__j" title={SLOT_META[k].label}><JerseyFlat u={ident.uniforms[k]} side="front" crest={crest} logo={logo} preview={preview} uid={`mini-${k}`} /></div>
                ))}
              </div>
            </div>
          )}

          {mode === "showcase" && (
            <div className="ds-panel">
              <h4><Px k="snow" />Stage</h4>
              <div className="ds-dim">
                <button type="button" className={`ds-tool ${!showOutdoor ? "is-on" : ""}`} onClick={() => setShowOutdoor(false)}>{arena.name}</button>
                <button type="button" className={`ds-tool ${showOutdoor ? "is-on" : ""}`} onClick={() => setShowOutdoor(true)}>Outdoors</button>
              </div>
              <p className="ds-hint">Showing the {SLOT_META[showcaseSlot].label} jersey over the ice. Drag to orbit, scroll to zoom.</p>
              {(outdoorGames?.events || []).length ? (
                <div className="ds-games">
                  {outdoorGames.events.map((e) => (
                    <div key={e.key} className={`ds-game ${e.user_involved ? "is-mine" : ""}`}>
                      <b>{e.title}</b>
                      <span>{e.away.abbr} @ {e.home.abbr} · {e.iso}</span>
                      <span>{e.venue}{e.result ? ` · ${e.result.away_goals}-${e.result.home_goals}` : ""}</span>
                    </div>
                  ))}
                </div>
              ) : null}
            </div>
          )}
        </aside>

        <div className="ds-stage" ref={stageRef}>
          {mode === "locker" && (
            <div className="ds-locker">
              <div className="ds-locker__stage" style={backdropFor("auto", ident.uniforms?.[slot] || ident.uniforms.home, ident.colors).style}>
                <Suspense fallback={<div className="ds-loading">Stitching…</div>}>
                  <UniformStudio3D uniform={ident.uniforms?.[slot] || ident.uniforms.home} crest={crest} crestFallbackSrc={crest ? null : logo} preview={preview} view="front" height="100%" autoRotate pixel={pixel} />
                </Suspense>
                <div className="ds-locker__tag"><b>{SLOT_META[ident.uniforms?.[slot] ? slot : "home"].label}</b><span>{preview.name || "Player"} #{preview.number}{preview.letter ? ` · ${preview.letter}` : ""}</span></div>
              </div>
              <div className="ds-locker__rack">
                {SLOTS.map((k) => (ident.uniforms?.[k] ? (
                  <button key={k} type="button" className={`ds-locker__hook ${slot === k ? "is-on" : ""}`} onClick={() => setSlot(k)}>
                    <span className="ds-locker__pair">
                      <JerseyFlat u={ident.uniforms[k]} side="front" crest={crest} logo={logo} preview={preview} uid={`lk-${k}-f`} />
                      <JerseyFlat u={ident.uniforms[k]} side="back" crest={crest} logo={logo} preview={preview} uid={`lk-${k}-b`} />
                    </span>
                    <b>{SLOT_META[k].label}</b>
                    <em onClick={(e) => { e.stopPropagation(); setSlot(k); setMode("jersey"); }}>Edit</em>
                  </button>
                ) : (
                  <button key={k} type="button" className="ds-locker__hook is-empty" disabled={!canEdit} onClick={() => { edit((d) => { d.uniforms[k] = seedUniform(k, d); }); setSlot(k); setMode("jersey"); }}>
                    <span className="ds-locker__pair ds-locker__pair--empty">+</span>
                    <b>{SLOT_META[k].label}</b>
                    <em>Start it</em>
                  </button>
                )))}
              </div>
            </div>
          )}

          {mode === "logo" && !is3D && (
            <div className="ds-crest-wrap">
              <CrestEditor
                crest={ident.crest}
                colors={ident.colors}
                options={options}
                initials={(ident.nickname || ident.abbreviation || "").split(" ").map((w) => w[0]).join("").slice(0, 3).toUpperCase()}
                onChange={(c) => edit((d) => { d.crest = c; d.use_custom_crest = true; })}
                info={{ city: ident.city, nickname: ident.nickname, year: ident.founded || new Date().getFullYear() }}
              />
            </div>
          )}
          {mode === "logo" && is3D && (
            <Stage3D camera={{ position: [0, 0.4, 6], fov: 40 }}>
              <color attach="background" args={["#0b1430"]} />
              <ambientLight intensity={0.6} />
              <directionalLight position={[3, 4, 5]} intensity={1.3} />
              <spotLight position={[-4, 3, 2]} intensity={40} color={ident.colors.secondary} />
              <BadgeLoader crest={ident.crest} />
              <OrbitControls enablePan={false} minDistance={3.5} maxDistance={10} />
            </Stage3D>
          )}

          {mode === "showcase" ? (
            <Stage3D camera={{ position: [0, 18, 34], fov: 42 }}>
              <ArenaScene ident={ident} arena={arena} crest={crest} logo={logo} outdoor={outdoorScene} jerseyImg={mode === "showcase" ? bannerImg : null} autoRotate={mode === "showcase"} history={history} />
            </Stage3D>
          ) : null}
          {mode === "showcase" ? (
            <div className="ds-offscreen" aria-hidden="true" ref={bannerRef}>
              <JerseyFlat u={showU} side="front" crest={crest} logo={null} preview={preview} uid="banner" />
            </div>
          ) : null}
          {mode === "showcase" ? (
            <div className="ds-marquee">
              <b>{SLOT_META[showcaseSlot].label}</b>
              <span>{outdoorScene ? (myGame ? `${myGame.venue} · ${myGame.iso}` : "Under the open sky") : arena.name}</span>
            </div>
          ) : null}
        </div>
      </div>
      )}
    </section>
  );
}

function BadgeLoader({ crest }) {
  const img = useCrestImg(crest, null);
  return <SpinBadge crestImg={img} />;
}
