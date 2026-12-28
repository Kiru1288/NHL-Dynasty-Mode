/**
 * Logo maker: a layered crest editor.
 *
 * Click a layer on the stage to pick it, drag to move, pull the corner handle to size and the top
 * knob to rotate (snaps to the grid, the centre lines and 15° steps). Layers are shapes, symbols,
 * polygons and stars, pen and pencil drawings with editable points, lettering with warps and
 * per-letter colours, ring text, ribbons, stripes, icons from the Iconify library
 * (api.iconify.design: game-icons.net CC BY 3.0, Material Design Icons, Font Awesome Free CC BY
 * 4.0) and pasted SVG. Every layer takes gradients, extra outlines, shadow / glow / bevel / inner
 * shadow, opacity, blend, clipping into the layer below and cut-outs. Icons and pasted art are
 * saved as plain path data, so the crest keeps working offline once it is made.
 */
import React, { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { Canvas } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import { SVGLoader } from "three-stdlib";
import {
  BLEND_MODES, CREST_FONTS, CREST_PRESETS, CrestBody, CrestSVG, SHAPE_PATHS, SYMBOL_PATHS, TEXT_WARPS,
  applyMatrix, badgeKit, crestChecks, crestPreset, crestToSvgString, invertMatrix, layerMatrix, nodesToPath,
} from "./crest";

const MAX_LAYERS = 24;
const MAX_NODES = 64;
export const ICON_API = "https://api.iconify.design";
const ICON_SETS = "game-icons,mdi,fa6-solid";
const QUICK = ["wolf", "bear", "eagle", "lion", "shark", "skull", "flame", "crown", "sword", "shield", "lightning", "anchor",
  "mountain", "maple leaf", "hockey", "horse", "owl", "snake", "tree", "star"];
const SHAPES_ALL = Object.keys(SHAPE_PATHS);
const HEXRE = /^#[0-9a-f]{6}$/i;

export async function searchIcons(query, limit = 64) {
  const r = await fetch(`${ICON_API}/search?query=${encodeURIComponent(query)}&limit=${limit}&prefixes=${ICON_SETS}`);
  if (!r.ok) throw new Error("search failed");
  const j = await r.json();
  return Array.isArray(j.icons) ? j.icons : [];
}

/** Geometry of an SVG body as path strings (circles, ellipses, rects, polygons and lines become paths). */
function svgGeometry(markup) {
  const doc = new DOMParser().parseFromString(markup, "image/svg+xml");
  const paths = [];
  doc.querySelectorAll("path").forEach((el) => { const d = el.getAttribute("d"); if (d) paths.push(d.trim()); });
  doc.querySelectorAll("circle, ellipse").forEach((el) => {
    const cx = Number(el.getAttribute("cx") || 0); const cy = Number(el.getAttribute("cy") || 0);
    const rx = Number(el.getAttribute("r") || el.getAttribute("rx") || 0); const ry = Number(el.getAttribute("r") || el.getAttribute("ry") || 0);
    if (rx && ry) paths.push(`M${cx - rx},${cy}a${rx},${ry} 0 1,0 ${2 * rx},0a${rx},${ry} 0 1,0 ${-2 * rx},0Z`);
  });
  doc.querySelectorAll("rect").forEach((el) => {
    const x = Number(el.getAttribute("x") || 0); const y = Number(el.getAttribute("y") || 0);
    const rw = Number(el.getAttribute("width") || 0); const rh = Number(el.getAttribute("height") || 0);
    if (rw && rh) paths.push(`M${x},${y}h${rw}v${rh}h${-rw}Z`);
  });
  doc.querySelectorAll("polygon, polyline").forEach((el) => {
    const pts = String(el.getAttribute("points") || "").trim().split(/[\s,]+/).map(Number).filter(Number.isFinite);
    if (pts.length >= 4) {
      let d = `M${pts[0]},${pts[1]}`;
      for (let i = 2; i + 1 < pts.length; i += 2) d += `L${pts[i]},${pts[i + 1]}`;
      paths.push(el.tagName.toLowerCase() === "polygon" ? `${d}Z` : d);
    }
  });
  const keep = [];
  let total = 0;
  for (const d of paths) {
    if (!/^[MmLlHhVvCcSsQqTtAaZz0-9eE.,\s+-]+$/.test(d)) continue;
    if (total + d.length > 28000 || keep.length >= 24) break;
    keep.push(d);
    total += d.length;
  }
  return { doc, paths: keep };
}

/** Fetch one icon and keep only its geometry (paths; circles and rects become paths). */
export async function loadIcon(fullName) {
  const [prefix, name] = String(fullName).split(":");
  const r = await fetch(`${ICON_API}/${prefix}.json?icons=${encodeURIComponent(name)}`);
  if (!r.ok) throw new Error("icon failed");
  const j = await r.json();
  const ic = j.icons?.[name];
  if (!ic?.body) throw new Error("icon missing");
  const w = Number(ic.width || j.width || 24);
  const h = Number(ic.height || j.height || 24);
  const { paths } = svgGeometry(`<svg xmlns="http://www.w3.org/2000/svg">${ic.body}</svg>`);
  if (!paths.length) throw new Error("no geometry");
  return { icon: fullName, vb: [Number(ic.left || 0), Number(ic.top || 0), w, h], paths };
}

/** Pasted SVG markup or a bare path "d": fitted by measuring its real bounds in the page. */
function importSvg(text) {
  const raw = String(text || "").trim();
  if (!raw) throw new Error("Paste SVG markup or path data first.");
  const markup = raw.startsWith("<") ? raw : `<svg xmlns="http://www.w3.org/2000/svg"><path d="${raw.replace(/"/g, "")}"/></svg>`;
  const { paths } = svgGeometry(markup);
  if (!paths.length) throw new Error("No shapes found. Paths, circles, rects and polygons work; text and images don't.");
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("style", "position:absolute;left:-9999px;top:0;width:10px;height:10px");
  const g = document.createElementNS(ns, "g");
  paths.forEach((d) => { const p = document.createElementNS(ns, "path"); p.setAttribute("d", d); g.appendChild(p); });
  svg.appendChild(g);
  document.body.appendChild(svg);
  let bb;
  try { bb = g.getBBox(); } finally { svg.remove(); }
  if (!bb || !(bb.width > 0) || !(bb.height > 0)) throw new Error("That art has no size.");
  return { icon: "custom:pasted", vb: [bb.x, bb.y, bb.width, bb.height], paths };
}

/** Icon library search (shared by the logo maker and the jersey's shoulder emblem). */
export function IconPicker({ onPick, compact = false }) {
  const [q, setQ] = useState("wolf");
  const [res, setRes] = useState([]);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const run = useCallback(async (term) => {
    const t = String(term || "").trim();
    if (!t) return;
    setBusy(true);
    setErr("");
    try {
      const icons = await searchIcons(t, compact ? 40 : 64);
      setRes(icons);
      if (!icons.length) setErr(`Nothing for "${t}". Try another word.`);
    } catch {
      setErr("The icon library needs an internet connection.");
    } finally {
      setBusy(false);
    }
  }, [compact]);
  useEffect(() => { run("wolf"); }, [run]);
  const pick = async (name) => {
    setBusy(true);
    try {
      onPick(await loadIcon(name));
    } catch {
      setErr("Couldn't load that icon. Pick another.");
    } finally {
      setBusy(false);
    }
  };
  return (
    <div className={`lm-icons ${compact ? "is-compact" : ""}`}>
      <form className="lm-icons__search" onSubmit={(e) => { e.preventDefault(); run(q); }}>
        <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Search icons: wolf, flame, sword…" />
        <button type="submit" className="ds-tool" disabled={busy}>{busy ? "…" : "Search"}</button>
      </form>
      <div className="lm-icons__quick">
        {QUICK.slice(0, compact ? 10 : QUICK.length).map((t) => <button key={t} type="button" onClick={() => { setQ(t); run(t); }}>{t}</button>)}
      </div>
      {err ? <p className="lm-icons__err">{err}</p> : null}
      <div className="lm-icons__grid">
        {res.map((full) => {
          const [p, n] = full.split(":");
          return (
            <button key={full} type="button" title={n.replace(/-/g, " ")} onClick={() => pick(full)} disabled={busy}>
              <img src={`${ICON_API}/${p}/${n}.svg?color=%23071233`} alt="" loading="lazy" />
            </button>
          );
        })}
      </div>
      <p className="lm-icons__credit">Icons via Iconify: game-icons.net (CC BY 3.0), Material Design Icons, Font Awesome Free.</p>
    </div>
  );
}

function ColorField({ label, value, onChange, allowNone = false, palette = [] }) {
  const none = value === "none" || !value;
  return (
    <div className="lm-color">
      <span>{label}</span>
      <div className="lm-color__row">
        {palette.map((c, i) => <button key={`${c}-${i}`} type="button" style={{ background: c }} className={value === c ? "is-on" : ""} onClick={() => onChange(c)} aria-label={c} />)}
        <label className="lm-color__custom"><input type="color" value={none ? "#000000" : value} onChange={(e) => onChange(e.target.value.toUpperCase())} />+</label>
        {allowNone ? <button type="button" className={`lm-color__none ${none ? "is-on" : ""}`} onClick={() => onChange("none")} title="None">∅</button> : null}
      </div>
    </div>
  );
}

function Slider({ label, value, min, max, step = 1, onChange }) {
  const v = Number.isFinite(Number(value)) ? Number(value) : min;
  return (
    <label className="lm-slider">
      <span>{label}</span>
      <input type="range" min={min} max={max} step={step} value={v} onChange={(e) => onChange(Number(e.target.value))} />
      <input className="lm-slider__num" type="number" min={min} max={max} step={step} value={Math.round(v * 100) / 100}
        onChange={(e) => { const n = Number(e.target.value); if (Number.isFinite(n)) onChange(Math.max(min, Math.min(max, n))); }} />
    </label>
  );
}

function Toggle({ label, on, onChange, title }) {
  return <button type="button" title={title} className={`ds-tool ${on ? "is-on" : ""}`} onClick={() => onChange(!on)}>{label}</button>;
}

function Section({ title, children, open = false }) {
  return (
    <details className="lm-sec" open={open}>
      <summary>{title}</summary>
      <div className="lm-sec__body">{children}</div>
    </details>
  );
}

const rnd = (a) => a[Math.floor(Math.random() * a.length)];
const shuffle = (a) => [...a].sort(() => Math.random() - 0.5);
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const round = (v, k = 100) => Math.round(v * k) / k;

/** "Generate": a random but tidy crest in the club's colours, now using the finishing tools too. */
function generateCrest(colors, initials, info) {
  const [a, b, c, d] = shuffle([colors.primary, colors.secondary, colors.accent, colors.neutral]);
  if (Math.random() < 0.3) {
    return badgeKit({ frame: rnd(["shield", "heater", "french", "circle", "scutum"]), top: rnd(["arc", "none"]), laurels: Math.random() < 0.5, stars: rnd([0, 1, 3, 5]), ribbon: Math.random() < 0.7, year: Math.random() < 0.5, finish: rnd(["flat", "bevel"]), font: rnd(["block", "cartoon", "serif", "athletic"]) }, colors, { ...info, initials });
  }
  const shape = rnd(["shield", "circle", "hexagon", "octagon", "chevron", "diamond", "arch", "banner", "roundel", "heater", "french", "scutum"]);
  const L = (id, kind, extra) => ({ id, kind, fill: "none", stroke: "none", stroke_width: 0, x: 0, y: 0, scale: 1, rotation: 0, visible: true, ...extra });
  const layers = [L("base", "shape", { shape, fill: a, stroke: b, stroke_width: 7, ...(Math.random() < 0.4 ? { grad: { to: c, angle: rnd([90, 135, 45]) } } : {}), ...(Math.random() < 0.3 ? { fx: { bevel: 3 } } : {}) })];
  if (Math.random() < 0.6) layers.push(L("inner", "shape", { shape, stroke: c, stroke_width: 3, scale: 0.83 }));
  if (Math.random() < 0.4) layers.push(L("band", "stripe", { fill: b, scale: 1.2, rotation: rnd([0, -30, 30, 90]), clip: true }));
  const ring = shape === "circle" || shape === "roundel";
  if (ring) {
    layers.push(L("ring", "arc", { text: String(info.city || info.nickname || "HOCKEY CLUB").toUpperCase().slice(0, 18), arc: "top", radius: 72, size: 16, font: rnd(["block", "athletic", "serif", "cartoon"]), fill: d, spacing: 3 }));
  }
  const fx = Math.random() < 0.5 ? { shadow: { color: "#000000", dx: 2, dy: 3, blur: 1.5, opacity: 0.45 } } : undefined;
  if (Math.random() < 0.55) {
    const sym = rnd(Object.keys(SYMBOL_PATHS).filter((k) => k !== "none"));
    layers.push(L("sym", "symbol", { symbol: sym, fill: d, stroke: b, stroke_width: 3, scale: ring ? 0.7 : 0.95, y: ring ? 6 : -4, fx }));
  } else {
    layers.push(L("mark", "text", { text: initials || "FC", font: rnd(["block", "serif", "athletic", "condensed", "rounded", "cartoon", "slab"]), fill: d, stroke: b, stroke_width: 3, scale: ring ? 0.8 : 1, warp: rnd(["none", "none", "arch", "bulge"]), bend: 14, fx, outlines: Math.random() < 0.4 ? [{ color: c, width: 3 }] : undefined }));
  }
  return { shape, layers };
}

/** Pencil strokes → a handful of smooth pen nodes (Ramer–Douglas–Peucker, then Catmull-Rom handles). */
function simplify(points, tol = 1.6) {
  if (points.length < 3) return points;
  const keep = new Array(points.length).fill(false);
  keep[0] = keep[points.length - 1] = true;
  const stack = [[0, points.length - 1]];
  while (stack.length) {
    const [s, e] = stack.pop();
    const [ax, ay] = points[s];
    const [bx, by] = points[e];
    const len = Math.hypot(bx - ax, by - ay) || 1;
    let best = -1, bi = -1;
    for (let i = s + 1; i < e; i += 1) {
      const dd = Math.abs((by - ay) * points[i][0] - (bx - ax) * points[i][1] + bx * ay - by * ax) / len;
      if (dd > best) { best = dd; bi = i; }
    }
    if (best > tol) { keep[bi] = true; stack.push([s, bi], [bi, e]); }
  }
  return points.filter((_, i) => keep[i]);
}

function smoothNodes(pts, closed) {
  const n = pts.length;
  return pts.map((p, i) => {
    const prev = pts[closed ? (i - 1 + n) % n : Math.max(0, i - 1)];
    const next = pts[closed ? (i + 1) % n : Math.min(n - 1, i + 1)];
    const tx = (next[0] - prev[0]) / 6, ty = (next[1] - prev[1]) / 6;
    const end = !closed && (i === 0 || i === n - 1);
    return [round(p[0], 10), round(p[1], 10), end ? 0 : round(-tx, 10), end ? 0 : round(-ty, 10), end ? 0 : round(tx, 10), end ? 0 : round(ty, 10)];
  });
}

// ------------------------------------------------------------------ 3D crest
/** Each normal layer (with its clipped and cut-out layers) becomes one raised plate over an extruded base. */
function useLayerTextures(svgs) {
  const [tex, setTex] = useState([]);
  useEffect(() => {
    let alive = true;
    const urls = [];
    Promise.all(svgs.map((svg) => new Promise((res) => {
      const im = new Image();
      const url = URL.createObjectURL(new Blob([svg], { type: "image/svg+xml" }));
      urls.push(url);
      im.onload = () => {
        const t = new THREE.Texture(im);
        if (THREE.SRGBColorSpace) t.colorSpace = THREE.SRGBColorSpace;
        t.anisotropy = 4;
        t.needsUpdate = true;
        res(t);
      };
      im.onerror = () => res(null);
      im.src = url;
    }))).then((ts) => {
      if (alive) setTex(ts);
      else ts.forEach((t) => t && t.dispose());
    });
    return () => { alive = false; urls.forEach((u) => URL.revokeObjectURL(u)); };
  }, [svgs]);
  useEffect(() => () => tex.forEach((t) => t && t.dispose()), [tex]);
  return tex;
}

const FINISH = {
  enamel: { roughness: 0.22, metalness: 0.05 },
  matte: { roughness: 0.9, metalness: 0 },
  metal: { roughness: 0.32, metalness: 0.85 },
  stitched: { roughness: 1, metalness: 0 },
};

function Crest3DScene({ crest, finish, depth }) {
  const groups = useMemo(() => {
    const out = [];
    (crest?.layers || []).filter((L) => L && L.visible !== false).forEach((L) => {
      if ((L.clip || L.cut) && out.length) out[out.length - 1].push(L);
      else if (!L.clip && !L.cut) out.push([L]);
    });
    return out;
  }, [crest]);
  const svgs = useMemo(() => groups.map((g) => crestToSvgString({ shape: crest?.shape, layers: g }, 512)), [groups, crest?.shape]);
  const tex = useLayerTextures(svgs);
  const slab = useMemo(() => {
    const d = SHAPE_PATHS[crest?.shape] || SHAPE_PATHS.shield;
    const data = new SVGLoader().parse(`<svg xmlns="http://www.w3.org/2000/svg"><path d="${d}" transform="scale(1.06)"/></svg>`);
    const shapes = data.paths.flatMap((p) => SVGLoader.createShapes(p));
    return new THREE.ExtrudeGeometry(shapes, { depth: 10, bevelEnabled: true, bevelThickness: 2.5, bevelSize: 2.5, bevelSegments: 3, curveSegments: 24 });
  }, [crest?.shape]);
  useEffect(() => () => slab.dispose(), [slab]);
  const first = (crest?.layers || [])[0] || {};
  const edge = HEXRE.test(String(first.stroke || "")) ? first.stroke : HEXRE.test(String(first.fill || "")) ? first.fill : "#333333";
  const f = FINISH[finish] || FINISH.enamel;
  const gap = depth;
  return (
    <group scale={0.012}>
      <mesh geometry={slab} scale={[1, -1, 1]} position={[0, 0, -12.5]}>
        <meshStandardMaterial color={edge} roughness={f.roughness} metalness={f.metalness} side={THREE.DoubleSide} />
      </mesh>
      {tex.map((t, i) => (t ? (
        <group key={i} position={[0, 0, 0.6 + i * gap]}>
          {gap > 0.6 ? [0.66, 0.33].map((k) => (
            <mesh key={k} position={[0, 0, -gap * k]}>
              <planeGeometry args={[200, 200]} />
              <meshStandardMaterial map={t} color="#5a5a5a" transparent alphaTest={0.4} roughness={0.8} />
            </mesh>
          )) : null}
          <mesh>
            <planeGeometry args={[200, 200]} />
            <meshStandardMaterial map={t} transparent alphaTest={0.05} roughness={f.roughness} metalness={f.metalness * 0.6} />
          </mesh>
        </group>
      ) : null))}
    </group>
  );
}

function Crest3D({ crest }) {
  const [finish, setFinish] = useState("enamel");
  const [depth, setDepth] = useState(2.2);
  const [spin, setSpin] = useState(true);
  return (
    <div className="lm-3d">
      <Canvas camera={{ position: [0.9, 0.3, 3.1], fov: 40 }} dpr={[1, 2]} gl={{ preserveDrawingBuffer: true, antialias: true }}>
        <color attach="background" args={["#0d1630"]} />
        <hemisphereLight args={["#ffffff", "#223355", 0.9]} />
        <directionalLight position={[2, 3, 4]} intensity={1.6} />
        <directionalLight position={[-3, -1, 2]} intensity={0.5} color="#9fb7ff" />
        <Crest3DScene crest={crest} finish={finish} depth={depth} />
        <OrbitControls enablePan={false} autoRotate={spin} autoRotateSpeed={1.6} minDistance={1.6} maxDistance={6} />
      </Canvas>
      <div className="lm-3d__bar">
        {Object.keys(FINISH).map((k) => <Toggle key={k} label={k} on={finish === k} onChange={() => setFinish(k)} />)}
        <Toggle label="Spin" on={spin} onChange={setSpin} />
        <label className="lm-slider lm-slider--inline"><span>Depth</span><input type="range" min={0.3} max={6} step={0.1} value={depth} onChange={(e) => setDepth(Number(e.target.value))} /></label>
      </div>
      <p className="lm-3d__hint">Drag to orbit, scroll to zoom. Each layer is a raised plate, the way a pin, patch or arena sign is built.</p>
    </div>
  );
}

// ------------------------------------------------------------------ checks view
function CrestChecks({ crest, colors }) {
  const checks = useMemo(() => crestChecks(crest), [crest]);
  const monos = [["#0B0B0B", "#FFFFFF", "One colour, dark"], ["#FFFFFF", colors.primary || "#102040", "One colour, reversed"], [colors.primary || "#102040", "#F3EFE4", "One colour, club"]];
  return (
    <div className="lm-checks">
      <div className="lm-checks__row">
        {monos.map(([ink, bg, label]) => (
          <figure key={label} style={{ background: bg }}><CrestSVG crest={crest} size={96} mono={ink} /><figcaption>{label}</figcaption></figure>
        ))}
      </div>
      <div className="lm-checks__row lm-checks__sizes">
        {[16, 24, 32, 48, 96].map((px) => (
          <figure key={px}><CrestSVG crest={crest} size={px} /><figcaption>{px}px</figcaption></figure>
        ))}
      </div>
      <div className="lm-checks__row">
        <figure className="is-jersey" style={{ background: "#F5F5F0" }}><CrestSVG crest={crest} size={88} /><figcaption>White jersey</figcaption></figure>
        <figure className="is-jersey" style={{ background: colors.primary || "#102040" }}><CrestSVG crest={crest} size={88} /><figcaption>Home jersey</figcaption></figure>
        <figure className="is-jersey" style={{ background: "#111111" }}><CrestSVG crest={crest} size={88} /><figcaption>Dark board</figcaption></figure>
      </div>
      <ul className="lm-checks__list">
        {checks.map((c, i) => <li key={i} className={`is-${c.level}`}>{c.text}</li>)}
      </ul>
    </div>
  );
}

// ------------------------------------------------------------------ editor
const KIND_LABEL = { shape: "Shape", symbol: "Symbol", poly: "Polygon", path: "Drawing", text: "Lettering", arc: "Ring text", ribbon: "Ribbon", stripe: "Stripe", icon: "Icon" };

export default function CrestEditor({ crest, colors, options, initials, onChange, info = {} }) {
  const layers = crest?.layers || [];
  const [sel, setSel] = useState(layers.length ? layers[layers.length - 1].id : null);
  const [tool, setTool] = useState("layers");
  const [view, setView] = useState("edit");
  const [mode, setMode] = useState("select"); // select | pen | pencil
  const [snap, setSnap] = useState({ grid: 5, centre: true, angle: true, showGrid: false, outside: false });
  const [bbox, setBbox] = useState(null);
  const [guides, setGuides] = useState({ v: false, h: false });
  const [nodeSel, setNodeSel] = useState(-1);
  const [pencil, setPencil] = useState(null);
  const [paste, setPaste] = useState("");
  const [pasteErr, setPasteErr] = useState("");
  const [kit, setKit] = useState({ frame: "shield", top: "arc", laurels: true, stars: 3, ribbon: true, year: true, finish: "bevel", font: "block", keepEmblem: true });
  const active = layers.find((l) => l.id === sel) || null;
  const palette = [colors.primary, colors.secondary, colors.accent, colors.neutral, "#FFFFFF", "#0B0B0B", "#C9A227", "#8A1C1C"];
  const svgRef = useRef(null);
  const rootRef = useRef(null);
  const gesture = useRef(null);
  const hist = useRef({ undo: [], redo: [] });
  const latest = useRef({ crest, sel });
  latest.current = { crest, sel };
  const [, bump] = useState(0);

  // History: each discrete change (and each drag, once) is one undo step.
  const record = useCallback(() => {
    const h = hist.current;
    h.undo.push(latest.current.crest);
    if (h.undo.length > 80) h.undo.shift();
    h.redo = [];
  }, []);
  const commit = useCallback((next) => { record(); onChange(next); bump((n) => n + 1); }, [record, onChange]);
  const undo = useCallback(() => {
    const h = hist.current;
    if (!h.undo.length) return;
    h.redo.push(latest.current.crest);
    onChange(h.undo.pop());
    bump((n) => n + 1);
  }, [onChange]);
  const redo = useCallback(() => {
    const h = hist.current;
    if (!h.redo.length) return;
    h.undo.push(latest.current.crest);
    onChange(h.redo.pop());
    bump((n) => n + 1);
  }, [onChange]);

  const setLayers = (next) => commit({ ...crest, layers: next });
  const update = (patch) => setLayers(layers.map((l) => (l.id === sel ? { ...l, ...patch } : l)));
  const liveUpdate = (id, patch) => {
    const c = latest.current.crest;
    onChange({ ...c, layers: c.layers.map((l) => (l.id === id ? { ...l, ...(typeof patch === "function" ? patch(l) : patch) } : l)) });
  };
  const newId = () => `l${Date.now().toString(36).slice(-5)}${Math.floor(Math.random() * 99)}`;
  const push = (layer, keepTool = false) => {
    if (layers.length >= MAX_LAYERS) return;
    setLayers([...layers, layer]);
    setSel(layer.id);
    if (!keepTool) setTool("layers");
  };
  const add = (kind, extra = {}) => {
    const id = newId();
    const base = { id, kind, fill: colors.secondary, stroke: "none", stroke_width: 0, x: 0, y: 0, scale: kind === "shape" ? 0.7 : 0.8, rotation: 0, visible: true };
    const nick = String(info.nickname || info.city || "HOCKEY CLUB").toUpperCase().slice(0, 20);
    const more = kind === "shape" ? { shape: "circle" }
      : kind === "symbol" ? { symbol: "star" }
      : kind === "text" ? { text: initials || "A", font: "block", fill: colors.neutral }
      : kind === "word" ? { kind: "text", text: nick.slice(0, 14), font: "athletic", size: 24, spacing: 2, fill: colors.neutral, scale: 1 }
      : kind === "arc" ? { text: String(info.city || info.nickname || "HOCKEY CLUB").toUpperCase().slice(0, 18), arc: "top", radius: 70, size: 16, font: "block", fill: colors.neutral, scale: 1 }
      : kind === "poly" ? { sides: 5, inner: 0.45, scale: 0.5, fill: colors.accent }
      : kind === "ribbon" ? { text: nick, style: "swallow", width: 150, height: 30, bend: 10, fill: colors.secondary, stroke: colors.neutral, stroke_width: 2, tail: colors.accent, text_color: colors.neutral, font: "block", scale: 1, y: 40 }
      : kind === "path" ? { nodes: [], closed: true, mirror: false, scale: 1, fill: colors.secondary, stroke: colors.neutral, stroke_width: 2 }
      : {};
    push({ ...base, ...more, ...extra }, kind === "path" || tool === "draw");
  };
  const move = (dir) => {
    const i = layers.findIndex((l) => l.id === sel);
    const j = i + dir;
    if (i < 0 || j < 0 || j >= layers.length) return;
    const next = [...layers];
    [next[i], next[j]] = [next[j], next[i]];
    setLayers(next);
  };
  const duplicate = (mirror = false) => {
    if (!active || layers.length >= MAX_LAYERS) return;
    const id = newId();
    const i = layers.findIndex((l) => l.id === sel);
    const next = [...layers];
    const copy = mirror
      ? { ...active, id, x: -Number(active.x || 0), flip_x: !active.flip_x, rotation: -Number(active.rotation || 0) }
      : { ...active, id, x: clamp(Number(active.x || 0) + 6, -60, 60), y: clamp(Number(active.y || 0) + 6, -60, 60) };
    next.splice(i + 1, 0, copy);
    setLayers(next);
    setSel(id);
  };
  const remove = () => {
    if (!active || layers.length <= 1) return;
    const next = layers.filter((l) => l.id !== sel);
    setLayers(next);
    setSel(next[next.length - 1]?.id || null);
    setMode("select");
  };

  // Selection box: measured from the rendered layer, so it fits every kind (text, icons, warps).
  // Runs after every render on purpose (any edit can move the box); setBbox bails out when unchanged.
  // eslint-disable-next-line react-hooks/exhaustive-deps
  useLayoutEffect(() => {
    const svg = svgRef.current;
    if (!svg || view !== "edit" || !sel) { setBbox(null); return; }
    const el = [...svg.querySelectorAll("[data-lid]")].find((n) => n.getAttribute("data-lid") === String(sel));
    let b = null;
    try { b = el && el.getBBox ? el.getBBox() : null; } catch { b = null; }
    const nb = b && b.width > 0 ? { x: b.x, y: b.y, w: b.width, h: b.height } : null;
    setBbox((o) => (o && nb && Math.abs(o.x - nb.x) + Math.abs(o.y - nb.y) + Math.abs(o.w - nb.w) + Math.abs(o.h - nb.h) < 0.05 ? o : nb));
  });

  const toSvg = (e) => {
    const svg = svgRef.current;
    if (!svg) return [0, 0];
    const pt = svg.createSVGPoint();
    pt.x = e.clientX;
    pt.y = e.clientY;
    const p = pt.matrixTransform(svg.getScreenCTM().inverse());
    return [p.x, p.y];
  };
  const snapPos = (x, y) => {
    let nx = x, ny = y, v = false, h = false;
    if (snap.grid > 0) { nx = Math.round(nx / snap.grid) * snap.grid; ny = Math.round(ny / snap.grid) * snap.grid; }
    if (snap.centre && Math.abs(x) < 3) { nx = 0; v = true; }
    if (snap.centre && Math.abs(y) < 3) { ny = 0; h = true; }
    return [clamp(Math.round(nx * 10) / 10, -60, 60), clamp(Math.round(ny * 10) / 10, -60, 60), v, h];
  };
  const toLocal = (L, x, y) => applyMatrix(invertMatrix(layerMatrix(L)), x, y);

  const hitLayer = (e) => {
    const els = document.elementsFromPoint ? document.elementsFromPoint(e.clientX, e.clientY) : [e.target];
    for (const el of els) {
      const n = el.closest?.("[data-lid]");
      if (!n || !svgRef.current?.contains(n)) continue;
      const L = latest.current.crest.layers.find((l) => String(l.id) === n.getAttribute("data-lid"));
      if (L && !L.locked) return L;
    }
    return null;
  };

  const onDown = (e) => {
    if (e.button !== 0) return;
    const [px, py] = toSvg(e);
    const hd = e.target.closest?.("[data-handle]");
    e.currentTarget.setPointerCapture?.(e.pointerId);
    const L = latest.current.crest.layers.find((l) => l.id === latest.current.sel);
    if (hd && L) {
      const kind = hd.getAttribute("data-handle");
      const idx = Number(hd.getAttribute("data-i") || -1);
      if (mode === "pen" && kind === "node" && idx === 0 && (L.nodes || []).length >= 3) { setMode("select"); setNodeSel(-1); return; }
      record();
      if (kind === "node" && idx >= 0 && nodeSel !== idx && e.detail < 2) setNodeSel(idx);
      gesture.current = { kind, idx, id: L.id, p0: [px, py], x0: Number(L.x || 0), y0: Number(L.y || 0), s0: Number(L.scale || 1), r0: Number(L.rotation || 0), nodes: (L.nodes || []).map((n) => [...n]) };
      return;
    }
    if (mode === "pencil") {
      setPencil([[px, py]]);
      gesture.current = { kind: "pencil" };
      return;
    }
    if (mode === "pen" && L && L.kind === "path") {
      const nodes = L.nodes || [];
      if (nodes.length >= MAX_NODES) return;
      const [lx, ly] = toLocal(L, px, py);
      record();
      const next = [...nodes.map((n) => [...n]), [round(lx, 10), round(ly, 10), 0, 0, 0, 0]];
      liveUpdate(L.id, { nodes: next });
      setNodeSel(next.length - 1);
      gesture.current = { kind: "newnode", id: L.id, idx: next.length - 1, nodes: next };
      return;
    }
    const hit = hitLayer(e);
    const target = hit || L;
    if (!target) return;
    if (hit && hit.id !== latest.current.sel) { setSel(hit.id); setNodeSel(-1); }
    if (target.locked) return;
    record();
    gesture.current = { kind: "move", id: target.id, p0: [px, py], x0: Number(target.x || 0), y0: Number(target.y || 0), raf: 0 };
  };

  const onMove = (e) => {
    const g = gesture.current;
    if (!g) return;
    const [px, py] = toSvg(e);
    if (g.kind === "pencil") {
      setPencil((pts) => (pts && pts.length < 600 ? [...pts, [Math.round(px * 10) / 10, Math.round(py * 10) / 10]] : pts));
      return;
    }
    cancelAnimationFrame(g.raf || 0);
    g.raf = requestAnimationFrame(() => {
      if (g.kind === "move") {
        const [nx, ny, v, h] = snapPos(g.x0 + px - g.p0[0], g.y0 + py - g.p0[1]);
        setGuides({ v, h });
        liveUpdate(g.id, { x: nx, y: ny });
      } else if (g.kind === "scale") {
        const d0 = Math.hypot(g.p0[0] - g.x0, g.p0[1] - g.y0) || 1;
        const d1 = Math.hypot(px - g.x0, py - g.y0);
        liveUpdate(g.id, { scale: round(clamp(g.s0 * (d1 / d0), 0.05, 3)) });
      } else if (g.kind === "rotate") {
        const a0 = Math.atan2(g.p0[1] - g.y0, g.p0[0] - g.x0);
        const a1 = Math.atan2(py - g.y0, px - g.x0);
        let r = g.r0 + ((a1 - a0) * 180) / Math.PI;
        if (snap.angle || e.shiftKey) r = Math.round(r / 15) * 15;
        r = ((((r + 180) % 360) + 360) % 360) - 180;
        liveUpdate(g.id, { rotation: Math.round(r) });
      } else if (g.kind === "node" || g.kind === "hin" || g.kind === "hout" || g.kind === "newnode") {
        liveUpdate(g.id, (L) => {
          const [lx, ly] = toLocal(L, px, py);
          const nodes = g.nodes.map((n) => [...n]);
          const n = nodes[g.idx];
          if (!n) return {};
          if (g.kind === "node") {
            let [sx, sy] = [lx, ly];
            if (snap.grid > 0 && !e.altKey) { sx = Math.round(sx / snap.grid) * snap.grid; sy = Math.round(sy / snap.grid) * snap.grid; }
            if (L.mirror && Math.abs(sx) < 3) sx = 0;
            n[0] = round(clamp(sx, -150, 150), 10);
            n[1] = round(clamp(sy, -150, 150), 10);
          } else if (g.kind === "newnode" || g.kind === "hout") {
            n[4] = round(lx - n[0], 10); n[5] = round(ly - n[1], 10);
            if (!e.altKey) { n[2] = -n[4]; n[3] = -n[5]; }
          } else {
            n[2] = round(lx - n[0], 10); n[3] = round(ly - n[1], 10);
            if (!e.altKey) { n[4] = -n[2]; n[5] = -n[3]; }
          }
          return { nodes };
        });
      }
    });
  };

  const onUp = () => {
    const g = gesture.current;
    gesture.current = null;
    setGuides({ v: false, h: false });
    if (g?.kind === "newnode") {
      // A tiny drag is a click: keep the corner sharp.
      const L = latest.current.crest.layers.find((l) => l.id === g.id);
      const n = L?.nodes?.[g.idx];
      if (n && Math.hypot(n[4], n[5]) < 2) liveUpdate(g.id, (LL) => ({ nodes: LL.nodes.map((m, i) => (i === g.idx ? [m[0], m[1], 0, 0, 0, 0] : m)) }));
    }
    if (g?.kind === "pencil" && pencil && pencil.length > 3) {
      const pts = simplify(pencil, 1.4).slice(0, MAX_NODES);
      const first = pts[0], last = pts[pts.length - 1];
      const closed = Math.hypot(first[0] - last[0], first[1] - last[1]) < 10 && pts.length > 3;
      const body = closed ? pts.slice(0, -1) : pts;
      if (body.length >= 2 && layers.length < MAX_LAYERS) {
        const id = newId();
        commit({ ...crest, layers: [...layers, { id, kind: "path", nodes: smoothNodes(body, closed), closed, mirror: false, x: 0, y: 0, scale: 1, rotation: 0, visible: true,
          fill: closed ? colors.secondary : "none", stroke: closed ? colors.neutral : colors.secondary, stroke_width: closed ? 2 : 5 }] });
        setSel(id);
      }
    }
    setPencil(null);
  };

  // Wheel: size the picked layer (non-passive so the page doesn't scroll under the cursor).
  useEffect(() => {
    const el = svgRef.current;
    if (!el) return undefined;
    let t = 0;
    const wheel = (e) => {
      const { crest: c, sel: s } = latest.current;
      const L = (c?.layers || []).find((l) => l.id === s);
      if (!L || L.locked) return;
      e.preventDefault();
      if (Date.now() - t > 600) { hist.current.undo.push(c); hist.current.redo = []; }
      t = Date.now();
      if (e.altKey) {
        onChange({ ...c, layers: c.layers.map((l) => (l.id === s ? { ...l, rotation: clamp(Math.round(Number(l.rotation || 0) + (e.deltaY < 0 ? 5 : -5)), -180, 180) } : l)) });
        return;
      }
      const sc = clamp(Number(L.scale || 1) + (e.deltaY < 0 ? 0.04 : -0.04), 0.05, 3);
      onChange({ ...c, layers: c.layers.map((l) => (l.id === s ? { ...l, scale: round(sc) } : l)) });
    };
    el.addEventListener("wheel", wheel, { passive: false });
    return () => el.removeEventListener("wheel", wheel);
  }, [onChange, view]);

  // Keyboard: nudge, delete, undo/redo, duplicate, order.
  const onKey = (e) => {
    const tag = (e.target.tagName || "").toLowerCase();
    if (tag === "input" || tag === "textarea" || tag === "select") return;
    const k = e.key;
    const mod = e.ctrlKey || e.metaKey;
    if (mod && (k === "z" || k === "Z")) { e.preventDefault(); if (e.shiftKey) redo(); else undo(); return; }
    if (mod && (k === "y" || k === "Y")) { e.preventDefault(); redo(); return; }
    if (!active) return;
    if (mod && (k === "d" || k === "D")) { e.preventDefault(); duplicate(); return; }
    if (k === "Delete" || k === "Backspace") {
      e.preventDefault();
      if (active.kind === "path" && nodeSel >= 0 && mode !== "select") {
        update({ nodes: (active.nodes || []).filter((_, i) => i !== nodeSel) });
        setNodeSel(-1);
      } else remove();
      return;
    }
    if (k === "Escape") { setMode("select"); setNodeSel(-1); return; }
    if (k === "[") { move(-1); return; }
    if (k === "]") { move(1); return; }
    const step = e.shiftKey ? 5 : 1;
    const dx = k === "ArrowLeft" ? -step : k === "ArrowRight" ? step : 0;
    const dy = k === "ArrowUp" ? -step : k === "ArrowDown" ? step : 0;
    if ((dx || dy) && !active.locked) {
      e.preventDefault();
      update({ x: clamp(Number(active.x || 0) + dx, -60, 60), y: clamp(Number(active.y || 0) + dy, -60, 60) });
    }
  };

  const layerName = (l) => (l.kind === "text" ? `“${l.text}”` : l.kind === "arc" ? `ring · ${l.text}` : l.kind === "ribbon" ? `ribbon · ${l.text}` : l.kind === "icon" ? String(l.icon || "icon").split(":").pop().replace(/-/g, " ")
    : l.kind === "poly" ? (Number(l.inner ?? 1) >= 0.999 ? `${l.sides || 5}-gon` : `${l.sides || 5}-point star`) : l.kind === "path" ? `drawing · ${(l.nodes || []).length} pts` : l.shape || l.symbol || l.kind);

  const emblemOf = () => [...layers].reverse().find((l) => ["icon", "symbol", "path", "poly"].includes(l.kind)) || null;
  const kitCrest = useMemo(() => badgeKit(kit, colors, { ...info, initials }, kit.keepEmblem ? emblemOf() : null),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [kit, colors, info, initials, layers]);

  const exportFile = (type) => {
    const svg = crestToSvgString(crest, 1024);
    const name = `${String(info.nickname || info.city || "crest").replace(/[^A-Za-z0-9]+/g, "_")}_crest`;
    const save = (href, ext) => { const a = document.createElement("a"); a.href = href; a.download = `${name}.${ext}`; a.click(); };
    if (type === "svg") {
      const url = URL.createObjectURL(new Blob([svg], { type: "image/svg+xml" }));
      save(url, "svg");
      setTimeout(() => URL.revokeObjectURL(url), 2000);
      return;
    }
    const im = new Image();
    const url = URL.createObjectURL(new Blob([svg], { type: "image/svg+xml" }));
    im.onload = () => {
      const cv = document.createElement("canvas");
      cv.width = cv.height = 1024;
      cv.getContext("2d").drawImage(im, 0, 0, 1024, 1024);
      save(cv.toDataURL("image/png"), "png");
      URL.revokeObjectURL(url);
    };
    im.src = url;
  };

  // ---------------------------------------------------------------- overlay (selection, nodes, guides)
  const overlay = [];
  if (snap.showGrid && snap.grid > 0) {
    for (let v = -100 + snap.grid; v < 100; v += snap.grid) {
      const major = Math.abs(v) % 25 < 0.01;
      overlay.push(<line key={`gx${v}`} x1={v} y1={-100} x2={v} y2={100} className={`lm-grid ${major ? "is-major" : ""}`} />);
      overlay.push(<line key={`gy${v}`} x1={-100} y1={v} x2={100} y2={v} className={`lm-grid ${major ? "is-major" : ""}`} />);
    }
  }
  if (guides.v) overlay.push(<line key="gv" x1={0} y1={-100} x2={0} y2={100} className="lm-guide" />);
  if (guides.h) overlay.push(<line key="gh" x1={-100} y1={0} x2={100} y2={0} className="lm-guide" />);
  if (active && active.kind === "path" && active.mirror) overlay.push(<line key="axis" x1={Number(active.x || 0)} y1={-100} x2={Number(active.x || 0)} y2={100} className="lm-axis" />);
  if (active && bbox && mode === "select" && !active.locked) {
    const ax = Number(active.x || 0), ay = Number(active.y || 0);
    overlay.push(
      <g key="sel" className="lm-sel">
        <rect x={bbox.x - 2} y={bbox.y - 2} width={bbox.w + 4} height={bbox.h + 4} />
        <line x1={bbox.x + bbox.w / 2} y1={bbox.y - 2} x2={bbox.x + bbox.w / 2} y2={bbox.y - 12} />
        <circle data-handle="rotate" cx={bbox.x + bbox.w / 2} cy={bbox.y - 14} r={3.6} className="lm-h lm-h--rot" />
        <rect data-handle="scale" x={bbox.x + bbox.w - 1.5} y={bbox.y + bbox.h - 1.5} width={7} height={7} className="lm-h" />
        <circle cx={ax} cy={ay} r={1.4} className="lm-pivot" />
      </g>,
    );
  }
  if (active && active.kind === "path" && (mode !== "select" || (active.nodes || []).length < 2)) {
    const M = layerMatrix(active);
    const nodes = active.nodes || [];
    nodes.forEach((n, i) => {
      const [x, y] = applyMatrix(M, n[0], n[1]);
      const showH = i === nodeSel || i === nodeSel - 1 || i === nodeSel + 1;
      if (showH && (n[2] || n[3])) {
        const [hx, hy] = applyMatrix(M, n[0] + n[2], n[1] + n[3]);
        overlay.push(<line key={`li${i}`} x1={x} y1={y} x2={hx} y2={hy} className="lm-hline" />, <circle key={`hi${i}`} data-handle="hin" data-i={i} cx={hx} cy={hy} r={2.2} className="lm-hdot" />);
      }
      if (showH && (n[4] || n[5])) {
        const [hx, hy] = applyMatrix(M, n[0] + n[4], n[1] + n[5]);
        overlay.push(<line key={`lo${i}`} x1={x} y1={y} x2={hx} y2={hy} className="lm-hline" />, <circle key={`ho${i}`} data-handle="hout" data-i={i} cx={hx} cy={hy} r={2.2} className="lm-hdot" />);
      }
      overlay.push(<rect key={`n${i}`} data-handle="node" data-i={i} x={x - 2.6} y={y - 2.6} width={5.2} height={5.2} className={`lm-node ${i === nodeSel ? "is-on" : ""} ${i === 0 ? "is-first" : ""}`} />);
    });
    if (nodes.length && active.closed === false) {
      const d = nodesToPath(nodes, false, false);
      if (d) overlay.push(<path key="open" d={d} transform={`matrix(${M.join(" ")})`} className="lm-openpath" />);
    }
  }
  if (pencil && pencil.length > 1) overlay.push(<polyline key="pencil" points={pencil.map((p) => p.join(",")).join(" ")} className="lm-pencil" />);

  const nodeOps = (fn) => update({ nodes: (active.nodes || []).map((n, i) => fn(n, i, active.nodes)) });
  const smoothNode = (n, i, all) => {
    const N = all.length;
    const closed = active.closed !== false;
    const prev = all[closed ? (i - 1 + N) % N : Math.max(0, i - 1)];
    const next = all[closed ? (i + 1) % N : Math.min(N - 1, i + 1)];
    const tx = (next[0] - prev[0]) / 6, ty = (next[1] - prev[1]) / 6;
    return [n[0], n[1], round(-tx, 10), round(-ty, 10), round(tx, 10), round(ty, 10)];
  };

  const isText = active && (active.kind === "text" || active.kind === "arc" || active.kind === "ribbon");
  const fx = active?.fx || {};
  const setFx = (k, v) => update({ fx: { ...fx, [k]: v || undefined } });
  const grad = active?.grad || null;
  const outs = Array.isArray(active?.outlines) ? active.outlines : [];

  return (
    <div className="lm" ref={rootRef} tabIndex={0} onKeyDown={onKey}>
      <aside className="lm-tools">
        <div className="lm-tabs">
          {[["layers", "Build"], ["draw", "Draw"], ["badge", "Badge kit"], ["icons", "Icons"], ["templates", "Templates"]].map(([k, label]) => (
            <button key={k} type="button" className={`ds-tool ${tool === k ? "is-on" : ""}`} onClick={() => setTool(k)}>{label}</button>
          ))}
        </div>
        {tool === "layers" && (
          <>
            <h5>Add a layer</h5>
            <div className="lm-add">
              {[["shape", "Shape"], ["symbol", "Symbol"], ["poly", "Star / polygon"], ["text", "Initials"], ["word", "Wordmark"], ["arc", "Ring text"], ["ribbon", "Ribbon"], ["stripe", "Stripe"]].map(([k, label]) => (
                <button key={k} type="button" className="ds-tool" disabled={layers.length >= MAX_LAYERS} onClick={() => add(k)}>+ {label}</button>
              ))}
              <button type="button" className="ds-tool" disabled={layers.length >= MAX_LAYERS} onClick={() => setTool("icons")}>+ Icon</button>
              <button type="button" className="ds-tool" disabled={layers.length >= MAX_LAYERS} onClick={() => setTool("draw")}>+ Draw</button>
            </div>
            <button type="button" className="ds-unveil lm-generate" onClick={() => { const c = generateCrest(colors, initials, info); commit(c); setSel(c.layers[c.layers.length - 1].id); }}>Generate a crest</button>
            <h5>Layers {layers.length}/{MAX_LAYERS}</h5>
            <ol className="lm-layers">
              {[...layers].reverse().map((l) => (
                <li key={l.id} className={`${l.id === sel ? "is-sel" : ""} ${l.visible === false ? "is-hidden" : ""} ${l.clip ? "is-clip" : ""} ${l.cut ? "is-cut" : ""}`} onClick={() => { setSel(l.id); setNodeSel(-1); if (l.kind !== "path") setMode("select"); }}>
                  <span className="lm-layers__sw" style={{ background: l.fill === "none" ? "transparent" : l.grad?.to ? `linear-gradient(${l.fill}, ${l.grad.to})` : l.fill, borderColor: l.stroke === "none" ? "#071233" : l.stroke }} />
                  <span className="lm-layers__name">{l.clip ? "↳ " : l.cut ? "✂ " : ""}{layerName(l)}</span>
                  <button type="button" title={l.locked ? "Unlock" : "Lock"} onClick={(e) => { e.stopPropagation(); setLayers(layers.map((x) => (x.id === l.id ? { ...x, locked: !x.locked } : x))); }}>{l.locked ? "🔒" : "·"}</button>
                  <button type="button" title={l.visible === false ? "Show" : "Hide"} onClick={(e) => { e.stopPropagation(); setLayers(layers.map((x) => (x.id === l.id ? { ...x, visible: x.visible === false } : x))); }}>{l.visible === false ? "◌" : "●"}</button>
                </li>
              ))}
            </ol>
            <div className="lm-row">
              <button type="button" className="ds-tool" onClick={() => move(1)} disabled={!active}>Up</button>
              <button type="button" className="ds-tool" onClick={() => move(-1)} disabled={!active}>Down</button>
              <button type="button" className="ds-tool" onClick={() => duplicate()} disabled={!active || layers.length >= MAX_LAYERS}>Copy</button>
              <button type="button" className="ds-tool" onClick={() => duplicate(true)} disabled={!active || layers.length >= MAX_LAYERS} title="Copy mirrored to the other side">Mirror copy</button>
              <button type="button" className="ds-tool ds-tool--warn" onClick={remove} disabled={!active || layers.length <= 1}>Delete</button>
            </div>
          </>
        )}
        {tool === "draw" && (
          <div className="lm-draw">
            <h5>Draw your own</h5>
            <div className="lm-add">
              <button type="button" className={`ds-tool ${mode === "pen" ? "is-on" : ""}`} disabled={layers.length >= MAX_LAYERS && !(active?.kind === "path")}
                onClick={() => { if (active?.kind !== "path" || (active.nodes || []).length >= 3) add("path"); setMode("pen"); setNodeSel(-1); }}>Pen (click points, drag for curves)</button>
              <button type="button" className={`ds-tool ${mode === "pencil" ? "is-on" : ""}`} disabled={layers.length >= MAX_LAYERS} onClick={() => setMode(mode === "pencil" ? "select" : "pencil")}>Pencil (freehand)</button>
              <button type="button" className="ds-tool" disabled={layers.length >= MAX_LAYERS} onClick={() => add("poly", { sides: 5, inner: 0.45 })}>+ Star</button>
              <button type="button" className="ds-tool" disabled={layers.length >= MAX_LAYERS} onClick={() => add("poly", { sides: 6, inner: 1 })}>+ Polygon</button>
            </div>
            <p className="ds-hint">Pen: click to drop points, drag while clicking to pull a curve. Drag points to move them, drag the round handles to bend (hold Alt to break the handle). Double-click a point to toggle sharp / smooth. Click the first point to close the shape. Delete removes the picked point, Esc finishes.</p>
            {active?.kind === "path" && (
              <div className="lm-nodes">
                <h5>{layerName(active)}</h5>
                <div className="lm-row">
                  <Toggle label={mode === "pen" ? "Adding points" : "Edit points"} on={mode === "pen"} onChange={(v) => setMode(v ? "pen" : "select")} />
                  <Toggle label="Closed" on={active.closed !== false} onChange={(v) => update({ closed: v })} />
                  <Toggle label="Mirror (symmetry)" on={!!active.mirror} onChange={(v) => update({ mirror: v })} title="Draw one half: the other side copies it across the centre line" />
                </div>
                <div className="lm-row">
                  <button type="button" className="ds-tool" onClick={() => nodeOps(smoothNode)}>Smooth all</button>
                  <button type="button" className="ds-tool" onClick={() => nodeOps((n) => [n[0], n[1], 0, 0, 0, 0])}>Sharp all</button>
                  <button type="button" className="ds-tool" disabled={nodeSel < 0} onClick={() => { update({ nodes: (active.nodes || []).filter((_, i) => i !== nodeSel) }); setNodeSel(-1); }}>Delete point</button>
                  <button type="button" className="ds-tool" onClick={() => { setMode("select"); setNodeSel(-1); }}>Done</button>
                </div>
                {nodeSel >= 0 && active.nodes?.[nodeSel] ? (
                  <div className="lm-row lm-row--nums">
                    {["X", "Y"].map((lab, k) => (
                      <label key={lab} className="lm-num"><span>{lab}</span><input type="number" value={active.nodes[nodeSel][k]} onChange={(e) => nodeOps((n, i) => (i === nodeSel ? n.map((v, j) => (j === k ? Number(e.target.value) || 0 : v)) : n))} /></label>
                    ))}
                  </div>
                ) : null}
              </div>
            )}
            <h5>Paste SVG</h5>
            <textarea className="lm-paste" rows={4} value={paste} onChange={(e) => setPaste(e.target.value)} placeholder='Paste <svg>…</svg> markup or a path "d" from any vector app.' />
            <div className="lm-row">
              <button type="button" className="ds-tool" disabled={layers.length >= MAX_LAYERS} onClick={() => {
                try {
                  const ic = importSvg(paste);
                  setPasteErr("");
                  push({ id: newId(), kind: "icon", ...ic, fill: colors.neutral, stroke: "none", stroke_width: 0, x: 0, y: 0, scale: 0.8, rotation: 0, visible: true });
                  setPaste("");
                } catch (err) { setPasteErr(err.message || "Couldn't read that SVG."); }
              }}>Import as layer</button>
            </div>
            {pasteErr ? <p className="lm-icons__err">{pasteErr}</p> : null}
          </div>
        )}
        {tool === "badge" && (
          <div className="lm-kit">
            <p className="ds-hint">Build a full badge in one go: frame, top lettering, laurels, stars, your emblem and a ribbon. Every piece lands as a normal layer you can keep editing.</p>
            <div className="lm-shapes">
              {["shield", "heater", "french", "scutum", "circle", "octagon", "hexagon", "chevron", "arch", "ticket"].map((sh) => (
                <button key={sh} type="button" className={kit.frame === sh ? "is-on" : ""} title={sh} onClick={() => setKit({ ...kit, frame: sh })}>
                  <CrestSVG crest={{ shape: sh, layers: [{ id: "p", kind: "shape", shape: sh, fill: "#071233", x: 0, y: 0, scale: 0.9, rotation: 0, visible: true }] }} size={30} />
                </button>
              ))}
            </div>
            <div className="lm-row">
              <Toggle label="City on top" on={kit.top === "arc"} onChange={(v) => setKit({ ...kit, top: v ? "arc" : "none" })} />
              <Toggle label="Laurels" on={kit.laurels} onChange={(v) => setKit({ ...kit, laurels: v })} />
              <Toggle label="Ribbon" on={kit.ribbon} onChange={(v) => setKit({ ...kit, ribbon: v })} />
              <Toggle label="EST year" on={kit.year} onChange={(v) => setKit({ ...kit, year: v })} />
              <Toggle label="Inner frame" on={kit.inner !== false} onChange={(v) => setKit({ ...kit, inner: v })} />
              <Toggle label="Bevel" on={kit.finish === "bevel"} onChange={(v) => setKit({ ...kit, finish: v ? "bevel" : "flat" })} />
              <Toggle label="Keep my emblem" on={kit.keepEmblem} onChange={(v) => setKit({ ...kit, keepEmblem: v })} title="Use the icon, symbol or drawing already on the crest" />
            </div>
            <div className="lm-row">
              <span className="lm-lab">Stars</span>
              {[0, 1, 3, 5].map((n) => <Toggle key={n} label={String(n)} on={kit.stars === n} onChange={() => setKit({ ...kit, stars: n })} />)}
            </div>
            <label className="lm-text"><span>Lettering</span>
              <select value={kit.font} onChange={(e) => setKit({ ...kit, font: e.target.value })}>{CREST_FONTS.map((f) => <option key={f} value={f}>{f}</option>)}</select>
            </label>
            <div className="lm-kit__preview"><CrestSVG crest={kitCrest} size={150} /></div>
            <button type="button" className="ds-unveil" onClick={() => { commit(kitCrest); setSel(kitCrest.layers[kitCrest.layers.length - 1].id); setTool("layers"); }}>Use this badge</button>
          </div>
        )}
        {tool === "icons" && (
          <IconPicker onPick={(ic) => {
            if (active?.kind === "icon") update({ ...ic });
            else push({ id: newId(), kind: "icon", ...ic, fill: colors.neutral, stroke: colors.secondary, stroke_width: 2, x: 0, y: 0, scale: 0.85, rotation: 0, visible: true });
          }} />
        )}
        {tool === "templates" && (
          <div className="lm-templates">
            {CREST_PRESETS.map((p) => {
              const c = crestPreset(p.id, colors, initials, info);
              return (
                <button key={p.id} type="button" onClick={() => { if (c) { commit(c); setSel(c.layers[c.layers.length - 1].id); setTool("layers"); } }}>
                  {c ? <CrestSVG crest={c} size={72} /> : null}
                  <span>{p.label}</span>
                </button>
              );
            })}
          </div>
        )}
      </aside>

      <div className="lm-stage">
        <div className="lm-stage__bar">
          {[["edit", "Edit"], ["checks", "Checks"], ["3d", "3D"]].map(([k, label]) => <Toggle key={k} label={label} on={view === k} onChange={() => setView(k)} />)}
          <span className="lm-stage__sep" />
          <button type="button" className="ds-tool" onClick={undo} disabled={!hist.current.undo.length} title="Undo (Ctrl+Z)">↶</button>
          <button type="button" className="ds-tool" onClick={redo} disabled={!hist.current.redo.length} title="Redo (Ctrl+Y)">↷</button>
          {view === "edit" && (
            <>
              <span className="lm-stage__sep" />
              <label className="lm-mini">Grid
                <select value={snap.grid} onChange={(e) => setSnap({ ...snap, grid: Number(e.target.value) })}>{[0, 1, 2, 5, 10].map((g) => <option key={g} value={g}>{g ? `${g}` : "off"}</option>)}</select>
              </label>
              <Toggle label="Show grid" on={snap.showGrid} onChange={(v) => setSnap({ ...snap, showGrid: v })} />
              <Toggle label="Centre snap" on={snap.centre} onChange={(v) => setSnap({ ...snap, centre: v })} />
              <Toggle label="15°" on={snap.angle} onChange={(v) => setSnap({ ...snap, angle: v })} title="Rotate in 15° steps (or hold Shift)" />
              <Toggle label="Show outside" on={snap.outside} onChange={(v) => setSnap({ ...snap, outside: v })} title="See layers past the silhouette clip" />
            </>
          )}
          <span className="lm-stage__sep" />
          <button type="button" className="ds-tool" onClick={() => exportFile("png")}>PNG</button>
          <button type="button" className="ds-tool" onClick={() => exportFile("svg")}>SVG</button>
        </div>
        {view === "edit" && (
          <>
            <svg ref={svgRef} className={`lm-stage__svg is-${mode}`} viewBox="-100 -100 200 200" width={420} height={420}
              onPointerDown={onDown} onPointerMove={onMove} onPointerUp={onUp} onPointerCancel={onUp}
              onDoubleClick={(e) => {
                const hd = e.target.closest?.("[data-handle='node']");
                if (!hd || !active || active.kind !== "path") return;
                const i = Number(hd.getAttribute("data-i"));
                nodeOps((n, j, all) => (j !== i ? n : n[2] || n[3] || n[4] || n[5] ? [n[0], n[1], 0, 0, 0, 0] : smoothNode(n, j, all)));
              }}>
              <rect x={-100} y={-100} width={200} height={200} className="lm-stage__bg" />
              {snap.outside ? <g opacity={0.25}><CrestBody crest={crest} noClip /></g> : null}
              <CrestBody crest={crest} />
              {overlay}
            </svg>
            <div className="lm-stage__minis" aria-hidden="true">
              <span className="is-dark"><CrestSVG crest={crest} size={54} /></span>
              <span className="is-light"><CrestSVG crest={crest} size={54} /></span>
              <span className="is-tiny"><CrestSVG crest={crest} size={26} /></span>
            </div>
            <p className="lm-stage__hint">
              {mode === "pen" ? "Pen: click to add points, drag for curves, click the first point to close. Esc to finish."
                : mode === "pencil" ? "Pencil: draw a shape. End near the start to close it into a fill."
                : active ? `Click a layer to pick it. Drag to move “${layerName(active)}”, corner to size, knob to rotate. Scroll sizes, Alt+scroll rotates, arrows nudge.` : "Click a layer to pick it"}
            </p>
          </>
        )}
        {view === "checks" && <CrestChecks crest={crest} colors={colors} />}
        {view === "3d" && <Crest3D crest={crest} />}
      </div>

      <aside className="lm-props">
        {active ? (
          <>
            <h5>{KIND_LABEL[active.kind] || active.kind}: {layerName(active)}</h5>
            {active.kind === "shape" && (
              <div className="lm-shapes">
                {(options?.crest_shapes || SHAPES_ALL).map((sh) => (
                  <button key={sh} type="button" className={active.shape === sh ? "is-on" : ""} title={sh} onClick={() => update({ shape: sh })}>
                    <CrestSVG crest={{ shape: sh, layers: [{ id: "p", kind: "shape", shape: sh, fill: "#071233", stroke: "none", stroke_width: 0, x: 0, y: 0, scale: 0.9, rotation: 0, visible: true }] }} size={30} />
                  </button>
                ))}
              </div>
            )}
            {active.kind === "symbol" && (
              <div className="lm-shapes">
                {(options?.crest_symbols || Object.keys(SYMBOL_PATHS)).filter((x) => x !== "none").map((sy) => (
                  <button key={sy} type="button" className={active.symbol === sy ? "is-on" : ""} title={sy} onClick={() => update({ symbol: sy })}>
                    <CrestSVG crest={{ shape: "circle", layers: [{ id: "p", kind: "symbol", symbol: sy, fill: "#071233", stroke: "none", stroke_width: 0, x: 0, y: 0, scale: 1.3, rotation: 0, visible: true }] }} size={30} />
                  </button>
                ))}
              </div>
            )}
            {active.kind === "poly" && (
              <>
                <Slider label="Points" value={active.sides ?? 5} min={3} max={12} onChange={(v) => update({ sides: v })} />
                <Slider label="Star depth" value={active.inner ?? 1} min={0.15} max={1} step={0.01} onChange={(v) => update({ inner: v })} />
              </>
            )}
            {active.kind === "stripe" && <Slider label="Thickness" value={active.thick ?? 18} min={2} max={80} onChange={(v) => update({ thick: v })} />}
            {active.kind === "path" && <button type="button" className="ds-tool" onClick={() => { setTool("draw"); setMode("pen"); }}>Edit points…</button>}
            {active.kind === "icon" && <button type="button" className="ds-tool" onClick={() => setTool("icons")}>Swap icon…</button>}

            {isText && (
              <Section title="Lettering" open>
                <label className="lm-text"><span>Text</span>
                  <input maxLength={active.kind === "text" ? 14 : 24} value={active.text || ""}
                    onChange={(e) => update({ text: e.target.value.replace(active.kind === "text" ? /[^A-Za-z0-9 .&'!#-]/g : /[^A-Za-z0-9 .&'!#\u2022-]/g, "") })} />
                </label>
                <label className="lm-text"><span>Font</span>
                  <select value={active.font || "block"} onChange={(e) => update({ font: e.target.value })}>
                    {(options?.crest_fonts || CREST_FONTS).map((f) => <option key={f} value={f}>{f}</option>)}
                  </select>
                </label>
                {active.kind === "text" && <Slider label="Size (0 = auto)" value={active.size ?? 0} min={0} max={120} onChange={(v) => update({ size: v || undefined })} />}
                {active.kind !== "text" && <Slider label="Letter size" value={active.size ?? 16} min={8} max={active.kind === "ribbon" ? 28 : 30} onChange={(v) => update({ size: v })} />}
                <Slider label="Spacing" value={active.spacing ?? (active.kind === "text" ? 0 : 2)} min={-6} max={20} step={0.5} onChange={(v) => update({ spacing: v })} />
                {active.kind === "text" && (
                  <>
                    <div className="lm-row lm-row--wrap">
                      {TEXT_WARPS.map((w) => <Toggle key={w} label={w} on={(active.warp || "none") === w} onChange={() => update({ warp: w })} />)}
                    </div>
                    {(active.warp || "none") !== "none" && <Slider label="Warp amount" value={active.bend ?? 30} min={-60} max={60} onChange={(v) => update({ bend: v })} />}
                    <div className="lm-letters">
                      <span className="lm-lab">Letter colours</span>
                      {[...String(active.text || "")].map((ch, i) => (ch === " " ? null : (
                        <label key={i} className="lm-letter" title={`Colour for ${ch}`}>
                          <input type="color" value={HEXRE.test(String(active.letter_colors?.[i] || "")) ? active.letter_colors[i] : HEXRE.test(String(active.fill || "")) ? active.fill : "#FFFFFF"}
                            onChange={(e) => { const lc = [...(active.letter_colors || [])]; while (lc.length <= i) lc.push(null); lc[i] = e.target.value.toUpperCase(); update({ letter_colors: lc }); }} />
                          <b>{ch}</b>
                        </label>
                      )))}
                      {active.letter_colors?.length ? <button type="button" className="ds-tool" onClick={() => update({ letter_colors: undefined })}>Clear</button> : null}
                    </div>
                  </>
                )}
                {active.kind === "arc" && (
                  <>
                    <div className="lm-row">
                      {["top", "bottom"].map((a) => <Toggle key={a} label={a} on={active.arc === a} onChange={() => update({ arc: a })} />)}
                      <button type="button" className="ds-tool" onClick={() => update({ text: `${String(active.text || "").replace(/\s*\u2022.*$/, "")} \u2022 EST ${info.year || 2026}`.slice(0, 24) })}>+ EST year</button>
                    </div>
                    <Slider label="Ring size" value={active.radius ?? 70} min={30} max={96} onChange={(v) => update({ radius: v })} />
                  </>
                )}
                {active.kind === "ribbon" && (
                  <>
                    <div className="lm-row">{["swallow", "flat"].map((st) => <Toggle key={st} label={st === "swallow" ? "Swallowtail" : "Flat ends"} on={(active.style || "swallow") === st} onChange={() => update({ style: st })} />)}</div>
                    <Slider label="Bend" value={active.bend ?? 10} min={-40} max={40} onChange={(v) => update({ bend: v })} />
                    <Slider label="Length" value={active.width ?? 150} min={60} max={200} onChange={(v) => update({ width: v })} />
                    <Slider label="Height" value={active.height ?? 30} min={14} max={50} onChange={(v) => update({ height: v })} />
                    <ColorField label="Lettering colour" value={active.text_color} palette={palette} onChange={(v) => update({ text_color: v })} />
                    <ColorField label="Tails" value={active.tail} allowNone palette={palette} onChange={(v) => update({ tail: v })} />
                  </>
                )}
              </Section>
            )}

            {active.id === layers[0]?.id && active.kind === "shape" && (
              <label className="lm-text"><span>Silhouette (clips everything)</span>
                <select value={crest.shape} onChange={(e) => commit({ ...crest, shape: e.target.value })}>
                  {(options?.crest_shapes || SHAPES_ALL).map((x) => <option key={x} value={x}>{x}</option>)}
                </select>
              </label>
            )}

            <Section title="Fill" open>
              <ColorField label={grad ? "From" : "Fill"} value={active.fill} allowNone palette={palette} onChange={(v) => update({ fill: v })} />
              <div className="lm-row">
                {[["solid", "Solid"], ["linear", "Gradient"], ["radial", "Radial"]].map(([k, label]) => (
                  <Toggle key={k} label={label} on={(grad ? grad.type || "linear" : "solid") === k}
                    onChange={() => update({ grad: k === "solid" ? undefined : { to: grad?.to || colors.accent, angle: grad?.angle ?? 90, ...(grad || {}), type: k } })} />
                ))}
              </div>
              {grad && (
                <>
                  <ColorField label="To" value={grad.to} palette={palette} onChange={(v) => update({ grad: { ...grad, to: v } })} />
                  <ColorField label="Middle (optional)" value={grad.via || "none"} allowNone palette={palette} onChange={(v) => update({ grad: { ...grad, via: v === "none" ? undefined : v } })} />
                  {(grad.type || "linear") === "linear" ? <Slider label="Angle" value={grad.angle ?? 90} min={-180} max={180} onChange={(v) => update({ grad: { ...grad, angle: v } })} />
                    : <Slider label="Centre height" value={grad.cy ?? 40} min={0} max={100} onChange={(v) => update({ grad: { ...grad, cy: v } })} />}
                </>
              )}
            </Section>

            <Section title={`Outline${outs.length ? `s (${outs.length + 1})` : ""}`} open>
              <ColorField label="Outline" value={active.stroke} allowNone palette={palette} onChange={(v) => update({ stroke: v })} />
              <Slider label="Width" value={active.stroke_width ?? 0} min={0} max={14} step={0.5} onChange={(v) => update({ stroke_width: v })} />
              {outs.map((o, i) => (
                <div key={i} className="lm-outline">
                  <ColorField label={`Outer outline ${i + 2}`} value={o.color} palette={palette} onChange={(v) => update({ outlines: outs.map((x, j) => (j === i ? { ...x, color: v } : x)) })} />
                  <Slider label="Width" value={o.width ?? 3} min={1} max={12} step={0.5} onChange={(v) => update({ outlines: outs.map((x, j) => (j === i ? { ...x, width: v } : x)) })} />
                  <button type="button" className="ds-tool ds-tool--warn" onClick={() => update({ outlines: outs.filter((_, j) => j !== i) })}>Remove</button>
                </div>
              ))}
              {outs.length < 3 && <button type="button" className="ds-tool" onClick={() => update({ outlines: [...outs, { color: outs.length % 2 ? colors.secondary : colors.accent, width: 3 }] })}>+ Outer outline</button>}
            </Section>

            <Section title="Effects">
              <div className="lm-row lm-row--wrap">
                <Toggle label="Drop shadow" on={!!fx.shadow} onChange={(v) => setFx("shadow", v ? { color: "#000000", dx: 3, dy: 4, blur: 2, opacity: 0.55 } : null)} />
                <Toggle label="Glow" on={!!fx.glow} onChange={(v) => setFx("glow", v ? { color: colors.accent, size: 5 } : null)} />
                <Toggle label="Bevel" on={!!fx.bevel} onChange={(v) => setFx("bevel", v ? 3 : null)} />
                <Toggle label="Inner shadow" on={!!fx.inner} onChange={(v) => setFx("inner", v ? { color: "#000000", dx: 2, dy: 3, blur: 3, opacity: 0.55 } : null)} />
              </div>
              {fx.shadow && (
                <div className="lm-fx">
                  <ColorField label="Shadow" value={fx.shadow.color} palette={palette} onChange={(v) => setFx("shadow", { ...fx.shadow, color: v })} />
                  <Slider label="Offset X" value={fx.shadow.dx ?? 3} min={-12} max={12} step={0.5} onChange={(v) => setFx("shadow", { ...fx.shadow, dx: v })} />
                  <Slider label="Offset Y" value={fx.shadow.dy ?? 4} min={-12} max={12} step={0.5} onChange={(v) => setFx("shadow", { ...fx.shadow, dy: v })} />
                  <Slider label="Blur" value={fx.shadow.blur ?? 2} min={0} max={10} step={0.5} onChange={(v) => setFx("shadow", { ...fx.shadow, blur: v })} />
                  <Slider label="Strength" value={fx.shadow.opacity ?? 0.55} min={0} max={1} step={0.05} onChange={(v) => setFx("shadow", { ...fx.shadow, opacity: v })} />
                </div>
              )}
              {fx.glow && (
                <div className="lm-fx">
                  <ColorField label="Glow" value={fx.glow.color} palette={palette} onChange={(v) => setFx("glow", { ...fx.glow, color: v })} />
                  <Slider label="Size" value={fx.glow.size ?? 5} min={1} max={14} onChange={(v) => setFx("glow", { ...fx.glow, size: v })} />
                </div>
              )}
              {fx.bevel ? <Slider label="Bevel depth" value={fx.bevel} min={1} max={8} step={0.5} onChange={(v) => setFx("bevel", v)} /> : null}
              {fx.inner && (
                <div className="lm-fx">
                  <ColorField label="Inner shadow" value={fx.inner.color} palette={palette} onChange={(v) => setFx("inner", { ...fx.inner, color: v })} />
                  <Slider label="Blur" value={fx.inner.blur ?? 3} min={0.5} max={8} step={0.5} onChange={(v) => setFx("inner", { ...fx.inner, blur: v })} />
                  <Slider label="Strength" value={fx.inner.opacity ?? 0.55} min={0} max={1} step={0.05} onChange={(v) => setFx("inner", { ...fx.inner, opacity: v })} />
                </div>
              )}
            </Section>

            <Section title="Transform" open>
              <div className="lm-row lm-row--nums">
                <label className="lm-num"><span>X</span><input type="number" min={-60} max={60} value={active.x ?? 0} onChange={(e) => update({ x: clamp(Number(e.target.value) || 0, -60, 60) })} /></label>
                <label className="lm-num"><span>Y</span><input type="number" min={-60} max={60} value={active.y ?? 0} onChange={(e) => update({ y: clamp(Number(e.target.value) || 0, -60, 60) })} /></label>
              </div>
              <Slider label="Size" value={active.scale ?? 1} min={0.05} max={3} step={0.01} onChange={(v) => update({ scale: v })} />
              <Slider label="Stretch wide" value={active.sx ?? 1} min={0.3} max={2.5} step={0.01} onChange={(v) => update({ sx: v })} />
              <Slider label="Stretch tall" value={active.sy ?? 1} min={0.3} max={2.5} step={0.01} onChange={(v) => update({ sy: v })} />
              <Slider label="Slant" value={active.skew ?? 0} min={-45} max={45} onChange={(v) => update({ skew: v })} />
              <Slider label="Rotate" value={active.rotation ?? 0} min={-180} max={180} onChange={(v) => update({ rotation: v })} />
              <div className="lm-row lm-row--wrap">
                <button type="button" className="ds-tool" onClick={() => update({ x: 0 })}>Centre ↔</button>
                <button type="button" className="ds-tool" onClick={() => update({ y: 0 })}>Centre ↕</button>
                <Toggle label="Flip ↔" on={!!active.flip_x} onChange={(v) => update({ flip_x: v })} />
                <Toggle label="Flip ↕" on={!!active.flip_y} onChange={(v) => update({ flip_y: v })} />
                <button type="button" className="ds-tool" onClick={() => update({ rotation: 0, scale: 1, sx: 1, sy: 1, skew: 0, flip_x: false, flip_y: false })}>Reset</button>
                {(() => {
                  const i = layers.findIndex((l) => l.id === sel);
                  const below = i > 0 ? layers[i - 1] : null;
                  return below ? <button type="button" className="ds-tool" onClick={() => update({ x: below.x || 0, y: below.y || 0 })}>Align to layer below</button> : null;
                })()}
              </div>
            </Section>

            <Section title="Layer">
              <Slider label="Opacity" value={active.opacity ?? 1} min={0.05} max={1} step={0.05} onChange={(v) => update({ opacity: v })} />
              <label className="lm-text"><span>Blend</span>
                <select value={active.blend || "normal"} onChange={(e) => update({ blend: e.target.value })}>{BLEND_MODES.map((b) => <option key={b} value={b}>{b}</option>)}</select>
              </label>
              <div className="lm-row lm-row--wrap">
                <Toggle label="Clip to layer below" on={!!active.clip} onChange={(v) => update({ clip: v, cut: v ? false : active.cut })} title="Only shows inside the shape under it, like stripes inside a shield" />
                <Toggle label="Cut out of layer below" on={!!active.cut} onChange={(v) => update({ cut: v, clip: v ? false : active.clip })} title="Punches this shape out of the layer under it" />
                <Toggle label="Lock" on={!!active.locked} onChange={(v) => update({ locked: v })} />
              </div>
            </Section>
          </>
        ) : <p className="ds-hint">Pick a layer on the left or click one on the crest, or generate a crest.</p>}
      </aside>
    </div>
  );
}
