import React, { useEffect, useMemo, useRef } from "react";
import PixelRink from "./pixelRink";
import { requestHead } from "../../utils/madePortrait";
import { teamLogoSrc } from "./TeamMark";

const CAM_KEY = "nhl.live.cam";
export const MEN_KEY = "nhl.live.men";
const readCam = () => {
  try {
    const c = JSON.parse(localStorage.getItem(CAM_KEY) || "null");
    if (!c || typeof c !== "object") return {};
    const n = (v, d) => (Number.isFinite(v) ? v : d);
    return { mode: c.mode === "behind" ? "behind" : "auto", yaw: Number.isFinite(c.yaw) ? c.yaw : null, tilt: n(c.tilt, 34), zoom: n(c.zoom, 1) };
  } catch {
    return {};
  }
};
const clampWheel = (d) => Math.max(-160, Math.min(160, d));
/** Three places to stand. The rest is up to the hand on the mouse. */
const SPOTS = [
  ["Side", { mode: "auto", yaw: null, tilt: 34, zoom: 1 }, "Beside the play, turning a little with it"],
  ["Behind", { mode: "behind", yaw: null, tilt: 30, zoom: 1.05 }, "Behind the attack, looking at the net"],
  ["Above", { mode: "auto", yaw: -90, tilt: 74, zoom: 0.72 }, "From the roof"],
];

/** The rink canvas and what is pinned to it. The playback loop drives it through `apiRef.current`; React only re-renders
 *  for replay frames, the goal stamp and the like. */
export default function LiveRink({ apiRef, mapRef, colors, teams, roster, bench, names, full, view: angle, mood, celebration, replay, wipe, onSkipReplay, buffering, rafters, bare, note }) {
  const boxRef = useRef(null);
  const canvasRef = useRef(null);
  const viewRef = useRef(null);
  const idle = useRef(0);
  const live = useRef({});
  live.current = { roster, bench, names, full, angle, mood, rafters };

  useEffect(() => {
    const cv = canvasRef.current;
    const box = boxRef.current;
    if (!cv || !cv.getContext || !cv.getContext("2d")) return undefined;
    const view = new PixelRink(cv);
    viewRef.current = view;
    view.setOrbit(readCam());
    let open = true;
    const men = () => { let on = true; try { on = localStorage.getItem(MEN_KEY) !== "pixel"; } catch { /* default */ } view.setMen(on, (p) => requestHead(p, () => open)); };
    men();
    window.addEventListener("nhl-live-men", men);
    const still = window.matchMedia ? window.matchMedia("(prefers-reduced-motion: reduce)") : null;
    const fit = () => {
      const r = box.getBoundingClientRect();
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      if (r.width < 10 || r.height < 10) return;
      view.dpr = dpr;
      view.resize(r.width, r.height, dpr);
      cv.style.width = `${view.W / dpr}px`;
      cv.style.height = `${view.H / dpr}px`;
    };
    fit();
    const ro = typeof ResizeObserver !== "undefined" ? new ResizeObserver(fit) : null;
    ro?.observe(box);
    window.addEventListener("resize", fit);
    let last = 0;
    let mapAt = 0;
    apiRef.current = {
      draw(fr) {
        const now = performance.now();
        const dt = last ? (now - last) / 1000 : 0.016;
        last = now;
        const L = live.current;
        const full_ = { ...fr, roster: L.roster, bench: L.bench, names: L.names, full: L.full && !fr.view, view: fr.view || L.angle, mood: L.mood, rafters: L.rafters, reduced: !!still?.matches };
        view.draw(full_, dt);
        if (now - mapAt > 90) {
          mapAt = now;
          view.map(mapRef.current, full_);
        }
      },
      effect: (name, a = {}) => view.effect(name, a),
      flood: () => view.flood(),
      scuff: () => view.scuff(),
      wet: (...a) => view.wet(...a),
      cleaned: () => view.cleaned(),
      shatter: (x) => {
        view.hole = x;
        view.litter = x === undefined ? null : Array.from({ length: 150 }, (_, i) => [x + (Math.random() - 0.5) * 20, -41 + Math.random() ** 2 * 20, i % 3 ? 1 : 2]);
      },
      turn: (yaw, tilt) => camRef.current.turn(yaw, tilt),
      zoom: (k) => camRef.current.zoom(k),
      power: (p) => view.setPower(p),
      cut: () => {
        view.cam.set = false;
        view.eyeCut = true;
        view.trail.length = 0;
        view.said = [];
        view.mem.clear();
      },
    };
    return () => {
      open = false;
      window.removeEventListener("nhl-live-men", men);
      view.setMen(false);
      apiRef.current = null;
      ro?.disconnect();
      window.removeEventListener("resize", fit);
    };
  }, [apiRef, mapRef]);

  // 3D: drag to go round the play, wheel or pinch to come closer
  const saveAt = useRef(0);
  const keep = () => {
    clearTimeout(saveAt.current);
    saveAt.current = setTimeout(() => {
      try {
        localStorage.setItem(CAM_KEY, JSON.stringify(viewRef.current?.orbit || {}));
      } catch {
        // private window: the angle is simply not remembered
      }
    }, 400);
  };
  const camRef = useRef(null);
  camRef.current = {
    turn: (yaw, tilt = 0) => {
      viewRef.current?.turn(yaw, tilt);
      keep();
    },
    zoom: (k) => {
      const v = viewRef.current;
      if (v) v.setOrbit({ zoom: (v.orbit?.zoom || 1) * k });
      keep();
    },
    go: (o) => {
      viewRef.current?.setOrbit(o);
      keep();
    },
  };
  const fingers = useRef(new Map());
  const dragged = useRef(0);
  const free = angle === "ice";
  useEffect(() => {
    const cv = canvasRef.current;
    if (!cv || !free) return undefined;
    const wheel = (e) => {
      e.preventDefault();
      camRef.current.zoom(Math.exp(-clampWheel(e.deltaY) * 0.0016));
    };
    cv.addEventListener("wheel", wheel, { passive: false });
    return () => cv.removeEventListener("wheel", wheel);
  }, [free]);
  const down = (e) => {
    if (!free || (e.pointerType === "mouse" && e.button !== 0)) return;
    fingers.current.set(e.pointerId, [e.clientX, e.clientY]);
    dragged.current = 0;
    e.currentTarget.setPointerCapture?.(e.pointerId);
  };
  const drag = (e) => {
    const was = fingers.current.get(e.pointerId);
    if (!free || !was) return;
    const now = [e.clientX, e.clientY];
    const other = [...fingers.current.entries()].find(([id]) => id !== e.pointerId)?.[1];
    if (other) {
      const a = Math.hypot(was[0] - other[0], was[1] - other[1]);
      const b = Math.hypot(now[0] - other[0], now[1] - other[1]);
      if (a > 12) camRef.current.zoom(b / a);
      dragged.current = 99;
    } else {
      dragged.current += Math.abs(now[0] - was[0]) + Math.abs(now[1] - was[1]);
      if (dragged.current > 5) {
        const w = Math.max(320, e.currentTarget.clientWidth);
        camRef.current.turn((-(now[0] - was[0]) / w) * 200, (now[1] - was[1]) * 0.18);
        e.currentTarget.classList.add("is-drag");
      }
    }
    fingers.current.set(e.pointerId, now);
  };
  const up = (e) => {
    fingers.current.delete(e.pointerId);
    e.currentTarget.classList.remove("is-drag");
  };

  const logoRef = useRef(null);
  const look = JSON.stringify([colors.home.uniform, colors.away.uniform, colors.home.kit, colors.away.trim, teams?.home?.abbr, teams?.away?.abbr, teams?.home?.look?.arena]);
  const paint = useMemo(() => ({ look, colors, teams }), [look]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    let gone = false;
    const go = () => !gone && viewRef.current?.setTeams(paint.colors, paint.teams);
    const src = paint.teams?.home?.look?.arena?.ice_logo === "none" ? null : teamLogoSrc(paint.teams?.home);
    if (src !== logoRef.current) viewRef.current?.setLogo(null); // same club, same crest: it never blinks off the ice
    logoRef.current = src;
    go();
    if (src) {
      const img = new Image();
      img.onload = () => {
        if (gone) return;
        viewRef.current?.setLogo(img);
        go();
      };
      img.onerror = () => {
        logoRef.current = null;
      };
      img.src = src;
    }
    ["home", "away"].forEach((s) => {
      const from = teamLogoSrc(paint.teams?.[s]);
      if (!from) return;
      const im = new Image();
      im.crossOrigin = "anonymous";
      im.onload = () => !gone && viewRef.current?.setCrest(s, im);
      im.src = from;
    });
    // The lettering on the ice needs the house fonts; paint again once they are in.
    const f = document.fonts;
    if (f?.load) Promise.all(["16px Silkscreen", "700 16px Silkscreen", "40px 'Archivo Black'", "800 28px 'Barlow Condensed'", "900 16px Nunito"].map((x) => f.load(x))).then(go, () => {});
    return () => {
      gone = true;
    };
  }, [paint]);

  const spot = (e) => {
    const r = canvasRef.current.getBoundingClientRect();
    const d = viewRef.current?.dpr || 1;
    return [(e.clientX - r.left) * d, (e.clientY - r.top) * d];
  };
  return (
    <div className="lg-rinkcell" ref={boxRef}>
      <canvas
        ref={canvasRef}
        className={`lg-canvas${free ? " is-free" : ""}`}
        onPointerDown={down}
        onPointerMove={drag}
        onPointerUp={up}
        onPointerCancel={up}
        role="img"
        aria-label="Live rink"
        onMouseMove={(e) => {
          if (viewRef.current) viewRef.current.mouse = spot(e);
          // the pointer gets out of the way of the game when it has not moved for two seconds
          const cv = e.currentTarget;
          cv.classList.remove("is-idle");
          clearTimeout(idle.current);
          idle.current = setTimeout(() => cv.classList.add("is-idle"), 2000);
        }}
        onMouseLeave={() => {
          if (viewRef.current) viewRef.current.mouse = null;
        }}
        onClick={() => {
          const v = viewRef.current;
          if (dragged.current > 5) return; // that was a turn of the camera, not a click on a player
          if (v) v.select = v.hover && v.hover !== v.select ? v.hover : null;
        }}
      />
      {free && (!replay || replay.kind === "tape") && !bare ? (
        <div className="lg-cam" role="group" aria-label="3D camera">
          <b>Drag to turn</b>
          <button type="button" onClick={() => camRef.current.turn(-45)} title="Go round to the left (Q)" aria-label="Turn left">◀</button>
          <button type="button" onClick={() => camRef.current.turn(45)} title="Go round to the right (E)" aria-label="Turn right">▶</button>
          <button type="button" onClick={() => camRef.current.zoom(1.25)} title="Closer (+)" aria-label="Closer">+</button>
          <button type="button" onClick={() => camRef.current.zoom(0.8)} title="Further back (-)" aria-label="Further back">−</button>
          {SPOTS.map(([label, o, tip]) => (
            <button key={label} type="button" className="is-word" onClick={() => camRef.current.go(o)} title={tip}>
              {label}
            </button>
          ))}
        </div>
      ) : null}
      {note && !replay && !celebration ? (
        <p key={note.key} className="lg-aside">
          {note.abbr ? <b style={colors[note.side]?.card}>{note.abbr}</b> : null}
          <span>{note.text}</span>
        </p>
      ) : null}
      {buffering ? <span className="lg-buffer" title="Waiting for the next stretch of play">Loading play</span> : null}
      {replay ? (
        <div className="lg-replayframe">
          <b>Replay</b>
          {replay.kind === "tape" ? null : <small>{replay.kind === "save" ? "the save" : replay.kind === "penalty" ? "the penalty" : "the goal"} · slow motion</small>}
          {replay.kind === "tape" ? null : <button type="button" className="lg-btn is-ghost is-sm" onClick={onSkipReplay} title="Back to live (R)">
            Skip
          </button>}
        </div>
      ) : null}
      {celebration ? (
        <div key={celebration.seq} className={`lg-goalburst is-${celebration.side}`} style={colors[celebration.side]?.card}>
          <strong>Goal!</strong>
          <em>{celebration.score}</em>
        </div>
      ) : null}
      {wipe ? (
        <div key={wipe.key} className="lg-wipe" aria-hidden="true">
          <span>{wipe.text}</span>
        </div>
      ) : null}
    </div>
  );
}
