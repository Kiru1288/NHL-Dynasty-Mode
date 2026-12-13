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
 *
 * Every change goes through the parent's `edit(fn)` draft, so nothing is saved until Unveil.
 */
import React, { Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import { CrestLayer, SHAPE_PATHS, FONT_FAMILY, crestToSvgString } from "./crest";
import CrestEditor from "./CrestEditor";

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
const PAINT_FIELDS = [
  ["body", "Body"], ["sleeve", "Sleeves"], ["shoulder", "Yoke"], ["stripe_color", "Stripe"], ["stripe_accent", "Stripe accent"],
  ["collar_color", "Collar"], ["number_color", "Numbers"], ["number_outline", "Number outline"], ["name_color", "Nameplate"],
];
const EXTRA_SWATCHES = ["#F3E9D2", "#FFFFFF", "#0B0B0B", "#8A1C1C", "#0E3B2E", "#C9A227", "#7A8CA3"];
const DEFAULT_ARENA = {
  ice_logo: "crest", boards_trim: "primary", name: "Home Arena", shape: "bowl", roof: "dome", lights: "show",
  seat_color: "#1E3A8A", seat_accent: "#F8FAFC", banner_color: "#F8FAFC", ice_tint: "#EAF6FF", center_line: "#D3242C",
  capacity: 18500, jumbotron: true,
};
const clone = (x) => JSON.parse(JSON.stringify(x));

export function arenaOf(ident) {
  const c = ident?.colors || {};
  return {
    ...DEFAULT_ARENA,
    seat_color: c.primary || DEFAULT_ARENA.seat_color,
    seat_accent: c.secondary || DEFAULT_ARENA.seat_accent,
    banner_color: c.secondary || DEFAULT_ARENA.banner_color,
    name: `${ident?.city || ident?.nickname || "Home"} Arena`,
    ...(ident?.arena || {}),
  };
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

function SleeveBands({ u, side, onPick }) {
  // Cuff runs from the outer tip to the inner corner; bands stack up the sleeve.
  const [cx, cy, ang] = side < 0 ? [33, 184, 29.5] : [367, 184, -29.5];
  return (
    <g transform={`translate(${cx} ${cy}) rotate(${ang})`} onClick={() => onPick("stripe_color")} className="ds-hit">
      <Bands u={u} x0={-70} y0={-64} w={140} h={260} />
    </g>
  );
}

function CrestInline({ crest, x, y, size, logo, id }) {
  if (!crest && logo) return <image href={logo} x={x - size / 2} y={y - size / 2} width={size} height={size} preserveAspectRatio="xMidYMid meet" />;
  if (!crest) return null;
  return (
    <svg x={x - size / 2} y={y - size / 2} width={size} height={size} viewBox="-100 -100 200 200" overflow="visible">
      <defs><clipPath id={`dsc-${id}`}><path d={SHAPE_PATHS[crest.shape] || SHAPE_PATHS.shield} transform="scale(1.06)" /></clipPath></defs>
      <g clipPath={`url(#dsc-${id})`}>{(crest.layers || []).map((L) => <CrestLayer key={L.id} layer={L} />)}</g>
    </svg>
  );
}

export function JerseyFlat({ u, side = "front", crest, logo, preview, onPick = () => {}, active, uid = "j" }) {
  const font = FONT_FAMILY[u.number_font] || FONT_FAMILY.block;
  const clipId = `dsj-${uid}-${side}`;
  const name = String(preview?.name || "").toUpperCase();
  const num = String(preview?.number ?? "");
  const hl = (k) => (active === k ? "ds-hit is-active" : "ds-hit");
  return (
    <svg className="ds-jersey" viewBox="0 0 400 440" xmlns="http://www.w3.org/2000/svg">
      <defs>
        <clipPath id={clipId}><path d={ALL_PATH} /></clipPath>
        <clipPath id={`${clipId}-t`}><path d={FRONT_PATH} /></clipPath>
        <path id={`${clipId}-arc`} d="M104,206 Q200,150 296,206" />
        <path id={`${clipId}-narc`} d="M120,118 Q200,88 280,118" />
        <filter id={`${clipId}-grain`}><feTurbulence type="fractalNoise" baseFrequency="0.9" numOctaves="2" seed="4" /><feColorMatrix values="0 0 0 0 0.45  0 0 0 0 0.35  0 0 0 0 0.2  0 0 0 0.55 0" /></filter>
      </defs>
      <g clipPath={`url(#${clipId})`}>
        <path d={SLEEVE_L} fill={u.sleeve} className={hl("sleeve")} onClick={() => onPick("sleeve")} />
        <path d={SLEEVE_R} fill={u.sleeve} className={hl("sleeve")} onClick={() => onPick("sleeve")} />
        <path d={FRONT_PATH} fill={u.body} className={hl("body")} onClick={() => onPick("body")} />
        <rect x="0" y="0" width="400" height="92" fill={u.shoulder} className={hl("shoulder")} onClick={() => onPick("shoulder")} />
        <SleeveBands u={u} side={-1} onPick={onPick} />
        <SleeveBands u={u} side={1} onPick={onPick} />
        {u.waist_stripe ? (
          <g clipPath={`url(#${clipId}-t)`} className={hl("stripe_color")} onClick={() => onPick("stripe_color")}>
            <Bands u={u} x0={0} y0={322} w={400} h={420} />
          </g>
        ) : null}
        {u.vintage ? <rect x="0" y="0" width="400" height="440" filter={`url(#${clipId}-grain)`} opacity="0.35" pointerEvents="none" /> : null}
      </g>
      {/* collar */}
      <g className={hl("collar_color")} onClick={() => onPick("collar_color")}>
        {side === "back" || u.collar === "crew" ? (
          <path d="M160,28 Q200,52 240,28 L236,24 Q200,44 164,24 Z M160,28 Q200,60 240,28 L240,36 Q200,68 160,36 Z" fill={u.collar_color} />
        ) : (
          <>
            <path d="M162,28 L200,84 L238,28 L226,28 L200,66 L174,28 Z" fill={u.collar_color} />
            {(u.laces || u.collar === "laced-v" || u.collar === "lace") ? (
              <g stroke={u.stripe_accent || "#fff"} strokeWidth="2.5" strokeLinecap="round">
                <path d="M190,40 L210,52 M210,40 L190,52 M192,54 L208,64 M208,54 L192,64" />
                <path d="M200,66 q-10,14 -16,26 M200,66 q10,14 16,26" fill="none" />
              </g>
            ) : null}
          </>
        )}
      </g>
      {side === "front" ? (
        <>
          {u.front_text ? (
            <text fontFamily={font} fontWeight="900" fontSize={Math.max(22, Math.min(46, 300 / Math.max(1, String(u.front_text).length)))} fill={u.number_color} stroke={u.number_outline} strokeWidth="5" paintOrder="stroke fill"
              textAnchor="middle" className={hl("number_color")} onClick={() => onPick("number_color")}>
              <textPath href={`#${clipId}-arc`} startOffset="50%" textLength={Math.min(200, String(u.front_text).length * 26)} lengthAdjust="spacingAndGlyphs">{String(u.front_text).toUpperCase()}</textPath>
            </text>
          ) : (
            <CrestInline crest={crest} logo={logo} x={200} y={196 + Number(u.crest_y || 0) * 120} size={130 * Number(u.crest_scale || 1)} id={`${uid}-${side}`} />
          )}
          {u.captain_letter && preview?.letter ? (
            <text x="262" y="124" textAnchor="middle" fontFamily={font} fontWeight="900" fontSize="30" fill={u.number_color} stroke={u.number_outline} strokeWidth="4" paintOrder="stroke fill">{preview.letter}</text>
          ) : null}
        </>
      ) : (
        <>
          {name ? (
            u.nameplate === "straight" ? (
              <text x="200" y="118" textAnchor="middle" fontFamily={font} fontWeight="900" fontSize="22" fill={u.name_color} className={hl("name_color")} onClick={() => onPick("name_color")}>{name}</text>
            ) : (
              <text fontFamily={font} fontWeight="900" fontSize="22" fill={u.name_color} textAnchor="middle" letterSpacing="2" className={hl("name_color")} onClick={() => onPick("name_color")}>
                <textPath href={`#${clipId}-narc`} startOffset="50%">{name}</textPath>
              </text>
            )
          ) : null}
          {num ? (
            <text x="200" y="268" textAnchor="middle" fontFamily={font} fontWeight="900" fontSize="150" fill={u.number_color} stroke={u.number_outline}
              strokeWidth="10" strokeLinejoin="round" paintOrder="stroke fill" className={hl("number_color")} onClick={() => onPick("number_color")}>{num}</text>
          ) : null}
          {num ? (
            <>
              <text x="78" y="110" textAnchor="middle" fontFamily={font} fontWeight="900" fontSize="22" fill={u.number_color} stroke={u.number_outline} strokeWidth="3" paintOrder="stroke fill" transform="rotate(-62 78 110)">{num}</text>
              <text x="322" y="110" textAnchor="middle" fontFamily={font} fontWeight="900" fontSize="22" fill={u.number_color} stroke={u.number_outline} strokeWidth="3" paintOrder="stroke fill" transform="rotate(62 322 110)">{num}</text>
            </>
          ) : null}
        </>
      )}
      <path d={ALL_PATH} fill="none" stroke="#071233" strokeWidth="5" strokeLinejoin="round" pointerEvents="none" />
    </svg>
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

function ArenaScene({ ident, arena, crest, logo, outdoor, jerseyImg, autoRotate }) {
  const crestImg = useCrestImg(crest, logo);
  const colors = ident.colors;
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

// ------------------------------------------------------------------ studio
export default function DesignStudio({
  ident, options, canEdit, edit, onUndo, onRedo, canUndo, canRedo, logo, preview, setPreview,
  initialSlot, initialMode, outdoorGames, onUnveil, saving, dirtyCount, clubLook,
}) {
  const [mode, setMode] = useState(initialMode || "jersey");
  const [dim, setDim] = useState("2d");
  const [slot, setSlot] = useState(initialSlot || "home");
  const [field, setField] = useState("body");
  const [grid, setGrid] = useState(true);
  const [view, setView] = useState("front");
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
  const palette = [ident.colors.primary, ident.colors.secondary, ident.colors.accent, ident.colors.neutral, ...EXTRA_SWATCHES];
  const setU = (k, v) => edit((d) => { d.uniforms[slot] = { ...(d.uniforms[slot] || seedUniform(slot, d)), [k]: v }; });
  const setA = (k, v) => edit((d) => { d.arena = { ...arenaOf(d), [k]: v, customized: true }; });
  const bannerKey = JSON.stringify([u, crest, preview]);
  const bannerImg = useSvgImage(bannerSvg, bannerKey);
  const myGame = (outdoorGames?.events || []).find((e) => e.user_involved);
  const showcaseSlot = OUTDOOR.has(slot) && u ? slot : "home";
  const showU = ident.uniforms?.[showcaseSlot] || ident.uniforms.home;
  const outdoorScene = mode === "showcase" && showOutdoor;
  const is3D = mode === "showcase" || dim === "3d";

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
          {[["jersey", "Jersey", "stick"], ["logo", "Logo", "crown"], ["arena", "Arena", "pin"], ["showcase", "Showcase", "star"]].map(([k, label, icon]) => (
            <button key={k} type="button" className={`ds-tool ${mode === k ? "is-on" : ""}`} onClick={() => setMode(k)}><Px k={icon} />{label}</button>
          ))}
        </div>
        <div className="ds-toolbar__group ds-dim">
          <button type="button" className={`ds-tool ${!is3D ? "is-on" : ""}`} disabled={mode === "showcase"} onClick={() => setDim("2d")}>2D</button>
          <button type="button" className={`ds-tool ${is3D ? "is-on" : ""}`} onClick={() => setDim("3d")}>3D</button>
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

      <p className="ds-live">
        {dirtyCount
          ? `${dirtyCount} change${dirtyCount === 1 ? "" : "s"} are still a draft. Apply writes them into this season.`
          : clubLook?.grade
            ? `Live look ${clubLook.grade}: ${Number(clubLook.home_edge) >= 0 ? "+" : ""}${Number(clubLook.home_edge).toFixed(2)} goals a home game, ${((Number(clubLook.gate_mult) - 1) * 100).toFixed(1)}% on the gate.`
            : "Apply a look and it changes home ice, attendance and merch for the rest of the season."}
        {" "}A louder barn and a cleaner sweater raise the home edge. A muddy one costs you. The crest replaces the stock logo on the hub.
      </p>
      <div className="ds-body">
        <aside className="ds-side">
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
          {(mode === "jersey" || mode === "showcase") && (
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

          {mode === "jersey" && !u && (
            <div className="ds-panel">
              <p className="ds-hint">No {SLOT_META[slot].label} jersey yet.{OUTDOOR.has(slot) ? " Outdoor sets lean throwback: cream base, laces, serif numbers." : ""}</p>
              <button type="button" className="ds-unveil" disabled={!canEdit} onClick={() => edit((d) => { d.uniforms[slot] = seedUniform(slot, d); })}>Start this jersey</button>
            </div>
          )}

          {mode === "jersey" && u && (
            <>
              <div className="ds-panel">
                <h4><Px k="flame" />Paint · {PAINT_FIELDS.find(([k]) => k === field)?.[1]}</h4>
                <div className="ds-fields">
                  {PAINT_FIELDS.map(([k, label]) => (
                    <button key={k} type="button" className={`ds-field ${field === k ? "is-on" : ""}`} onClick={() => setField(k)} title={label}>
                      <span style={{ background: u[k] }} />{label}
                    </button>
                  ))}
                </div>
                <div className="ds-swatches">
                  {palette.map((c, i) => <button key={`${c}-${i}`} type="button" style={{ background: c }} className={u[field] === c ? "is-on" : ""} onClick={() => setU(field, c)} aria-label={c} />)}
                  <label className="ds-swatches__custom"><input type="color" value={u[field] || "#000000"} onChange={(e) => setU(field, e.target.value.toUpperCase())} />+</label>
                </div>
                <p className="ds-hint">Tip: click any panel on the 2D template to pick it.</p>
              </div>
              <div className="ds-panel">
                <h4><Px k="whistle" />Cut &amp; trim</h4>
                {[["stripe", "Stripes", options?.stripes], ["collar", "Collar", options?.collars], ["number_font", "Numbers", options?.number_fonts], ["nameplate", "Nameplate", options?.nameplates]].map(([k, label, opts]) => (
                  <label key={k} className="ds-row"><span>{label}</span>
                    <select value={u[k]} onChange={(e) => setU(k, e.target.value)}>{(opts || []).map((o) => <option key={o} value={o}>{o}</option>)}</select>
                  </label>
                ))}
                <label className="ds-row"><span>Chest text</span><input maxLength={14} placeholder="crest instead" value={u.front_text || ""} onChange={(e) => setU("front_text", e.target.value.toUpperCase())} /></label>
                {[["waist_stripe", "Waist stripes"], ["laces", "Laces"], ["vintage", "Vintage wash"], ["captain_letter", "Captain letter"]].map(([k, label]) => (
                  <label key={k} className="ds-check"><input type="checkbox" checked={!!u[k]} onChange={(e) => setU(k, e.target.checked)} /><span>{label}</span></label>
                ))}
                {[["crest_scale", "Crest size", 0.5, 1.5, 0.05], ["crest_y", "Crest height", -0.3, 0.3, 0.01]].map(([k, label, lo, hi, st]) => (
                  <label key={k} className="ds-row"><span>{label}</span><input type="range" min={lo} max={hi} step={st} value={u[k] ?? (k === "crest_scale" ? 1 : 0)} onChange={(e) => setU(k, Number(e.target.value))} /></label>
                ))}
                {!["home", "away"].includes(slot) ? <button type="button" className="ds-tool ds-tool--warn" onClick={() => edit((d) => { d.uniforms[slot] = null; })}>Remove {SLOT_META[slot].label}</button> : null}
              </div>
              <div className="ds-panel">
                <h4><Px k="heart" />Preview player</h4>
                <label className="ds-row"><span>Name</span><input maxLength={14} value={preview.name} onChange={(e) => setPreview({ ...preview, name: e.target.value })} /></label>
                <label className="ds-row"><span>Number</span><input type="number" min={0} max={99} value={preview.number} onChange={(e) => setPreview({ ...preview, number: Math.max(0, Math.min(99, Number(e.target.value) || 0)) })} /></label>
                <label className="ds-row"><span>Letter</span><select value={preview.letter} onChange={(e) => setPreview({ ...preview, letter: e.target.value })}><option value="C">C</option><option value="A">A</option><option value="">none</option></select></label>
              </div>
            </>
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

          {mode === "arena" && (
            <div className="ds-panel">
              <h4><Px k="pin" />Arena</h4>
              <label className="ds-row"><span>Name</span><input maxLength={40} value={arena.name} onChange={(e) => setA("name", e.target.value)} /></label>
              {[["shape", "Bowl", options?.arena_shapes || ["bowl", "horseshoe", "octagon", "barn"]], ["roof", "Roof", options?.arena_roofs || ["dome", "truss", "barn", "open"]], ["lights", "Lights", options?.arena_lights || ["show", "warm", "cool"]], ["ice_logo", "Centre ice", ["crest", "wordmark", "none"]], ["boards_trim", "Boards trim", ["primary", "secondary", "accent"]]].map(([k, label, opts]) => (
                <label key={k} className="ds-row"><span>{label}</span><select value={arena[k]} onChange={(e) => setA(k, e.target.value)}>{opts.map((o) => <option key={o} value={o}>{o}</option>)}</select></label>
              ))}
              {[["seat_color", "Seats"], ["seat_accent", "Seat aisles"], ["banner_color", "Banners"], ["ice_tint", "Ice tint"], ["center_line", "Red lines"]].map(([k, label]) => (
                <label key={k} className="ds-row ds-row--color"><span>{label}</span><input type="color" value={arena[k]} onChange={(e) => setA(k, e.target.value.toUpperCase())} /></label>
              ))}
              <label className="ds-row"><span>Capacity {Number(arena.capacity).toLocaleString()}</span><input type="range" min={12000} max={24000} step={250} value={arena.capacity} onChange={(e) => setA("capacity", Number(e.target.value))} /></label>
              <label className="ds-check"><input type="checkbox" checked={!!arena.jumbotron} onChange={(e) => setA("jumbotron", e.target.checked)} /><span>Centre-hung jumbotron</span></label>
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
          {mode === "jersey" && u && !is3D && (
            <div className="ds-flat">
              <figure><JerseyFlat u={u} side="front" crest={crest} logo={logo} preview={preview} onPick={setField} active={field} uid="main" /><figcaption>Front</figcaption></figure>
              <figure><JerseyFlat u={u} side="back" crest={crest} logo={logo} preview={preview} onPick={setField} active={field} uid="main" /><figcaption>Back</figcaption></figure>
            </div>
          )}
          {mode === "jersey" && u && is3D && (
            <div className="ds-3d">
              <div className="ds-3d__views">
                {["front", "side", "back"].map((v) => <button key={v} type="button" className={`ds-tool ${view === v ? "is-on" : ""}`} onClick={() => setView(v)}>{v}</button>)}
              </div>
              <Suspense fallback={<div className="ds-loading">Stitching…</div>}>
                <UniformStudio3D uniform={u} crest={crest} crestFallbackSrc={crest ? null : logo} preview={preview} view={view} height="100%" />
              </Suspense>
            </div>
          )}
          {mode === "jersey" && !u && <div className="ds-empty"><Px k="stick" />Empty hanger. Start the {SLOT_META[slot].label} jersey from the sidebar.</div>}

          {mode === "logo" && !is3D && (
            <div className="ds-crest-wrap">
              <CrestEditor
                crest={ident.crest}
                colors={ident.colors}
                options={options}
                initials={(ident.nickname || ident.abbreviation || "").split(" ").map((w) => w[0]).join("").slice(0, 3).toUpperCase()}
                onChange={(c) => edit((d) => { d.crest = c; d.use_custom_crest = true; })}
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

          {mode === "arena" && !is3D && <div className="ds-plan"><ArenaPlan ident={ident} arena={arena} crest={crest} logo={logo} /></div>}
          {(mode === "arena" && is3D) || mode === "showcase" ? (
            <Stage3D camera={{ position: [0, 18, 34], fov: 42 }}>
              <ArenaScene ident={ident} arena={arena} crest={crest} logo={logo} outdoor={outdoorScene} jerseyImg={mode === "showcase" ? bannerImg : null} autoRotate={mode === "showcase"} />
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
    </section>
  );
}

function BadgeLoader({ crest }) {
  const img = useCrestImg(crest, null);
  return <SpinBadge crestImg={img} />;
}
