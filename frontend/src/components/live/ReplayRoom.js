import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import LiveRink from "./LiveRink";


const STEP = 0.1; // one frame of tape
const lerp = (a, b, k) => a + (b - a) * k;
const turnTo = (a, b, k) => a + ((((b - a) % 360) + 540) % 360 - 180) * k;

/** Where each camera stands for this play. `x, y` is what it looks at. */
export function camerasFor(clip, why) {
  const frames = clip?.frames || [];
  const key = frames[clip.key] || frames[0];
  const [sx, sy] = clip.spot || key.pk;
  const end = sx >= 0 ? 1 : -1;
  if (why === "offside") {
    const mid = (sy + (key.pk?.[1] ?? 0)) / 2;
    const near = Math.max(1, Math.min(2.1, 52 / (Math.abs(sy - (key.pk?.[1] ?? 0)) + 20))); // he and the puck are both in the picture
    return [
      ["Blue line", { x: clip.line, y: mid, yaw: -90, tilt: 30, zoom: near }],
      ["His skate", { x: clip.line, y: sy, yaw: -90, tilt: 14, zoom: 2.6 }],
      ["Above", { x: clip.line, y: mid, yaw: -90, tilt: 74, zoom: near * 0.85 }],
      ["TV", null],
    ];
  }
  return [
    ["Net", { x: end * 84, y: sy * 0.5, yaw: end > 0 ? 62 : 118, tilt: 24, zoom: 2.2 }],
    ["Above", { x: end * 83, y: sy * 0.4, yaw: -90, tilt: 74, zoom: 2.1 }],
    ["Behind", { x: end * 80, y: sy * 0.5, yaw: end > 0 ? 180 : 0, tilt: 26, zoom: 1.9 }],
    ["TV", null],
  ];
}

/** The picture at time `t` of the tape, with men and puck moved smoothly between two frames. */
export function frameAt(frames, t) {
  let i = 0;
  while (i < frames.length - 2 && frames[i + 1].t <= t) i += 1;
  const a = frames[i];
  const b = frames[Math.min(i + 1, frames.length - 1)];
  const span = b.t - a.t;
  const k = span > 0 ? Math.max(0, Math.min(1, (t - a.t) / span)) : 0;
  const next = new Map(b.p.map((r) => [r[0], r]));
  const pos = new Map();
  a.p.forEach((r) => {
    const n = next.get(r[0]) || r;
    pos.set(r[0], [lerp(r[1], n[1], k), lerp(r[2], n[2], k), turnTo(r[3], n[3], k), k < 0.5 ? r[4] : n[4]]);
  });
  return { pos, pk: [lerp(a.pk[0], b.pk[0], k), lerp(a.pk[1], b.pk[1], k)], pz: lerp(a.pz || 0, b.pz || 0, k), carrier: a.c };
}

/** The video room: the last seconds of the play, to run back, slow down and step through. */
export default function ReplayRoom({ clip, why, colors, teams, roster, tag, turn = false, children }) {
  const frames = clip.frames;
  const last = frames[frames.length - 1].t;
  const keyT = frames[clip.key]?.t ?? last;
  const cams = useMemo(() => camerasFor(clip, why), [clip, why]);
  const api = useRef(null);
  const noMap = useRef(null);
  const head = useRef(0);
  const rate = useRef(1);
  const run = useRef(true);
  const cam = useRef(0);
  const loop = useRef(0);
  const off = useRef({ yaw: 0, tilt: 0 }); // how far you turned the camera yourself
  const grip = useRef(null);
  const bar = useRef(null);
  const [shown, setShown] = useState({ cam: 0, run: true, rate: 1 });
  const set = useCallback((o) => {
    if (o.cam !== undefined) {
      cam.current = o.cam;
      off.current = { yaw: 0, tilt: 0 };
      api.current?.cut();
    }
    if (o.run !== undefined) run.current = o.run;
    if (o.rate !== undefined) rate.current = o.rate;
    setShown((s) => ({ ...s, ...o }));
  }, []);
  const go = useCallback(
    (t, stop = true) => {
      head.current = Math.max(0, Math.min(last, t));
      loop.current = 9;
      if (stop) set({ run: false });
    },
    [last, set]
  );

  useEffect(() => {
    let id = 0;
    let was = performance.now();
    const tick = (now) => {
      const dt = Math.min(0.1, (now - was) / 1000);
      was = now;
      if (run.current) {
        // first look at full speed, then slow, then it stops on the moment that matters
        const slow = loop.current === 1 && Math.abs(head.current - keyT) < 0.7 ? 0.25 : 1;
        head.current += dt * rate.current * slow;
        if (loop.current === 1 && head.current >= keyT) {
          head.current = keyT;
          loop.current = 9;
          set({ run: false });
        } else if (head.current >= last) {
          head.current = 0;
          if (loop.current < 9) loop.current += 1;
          api.current?.cut();
        }
      }
      const f = frameAt(frames, head.current);
      const base = cams[cam.current][1];
      const stand = base && { ...base, yaw: base.yaw + off.current.yaw, tilt: Math.max(6, Math.min(86, base.tilt + off.current.tilt)) };
      api.current?.draw({ ...f, look: stand ? [stand.x, stand.y] : f.pk, stand: stand || undefined, close: false, ph: "play", view: "ice", names: "off", mark: clip.mark, tidy: true, quiet: true, warm: false });
      if (bar.current) bar.current.value = String(head.current);
      id = requestAnimationFrame(tick);
    };
    id = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(id);
  }, [cams, clip.mark, frames, keyT, last, set]);

  const step = (n) => go(Math.round((head.current + n * STEP) * 10) / 10);
  const keys = (e) => {
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      e.preventDefault();
      step(e.key === "ArrowLeft" ? -1 : 1);
    }
  };
  return (
    <div className="lg-room" onKeyDown={keys}>
      <div
        className={`lg-room__screen${turn ? " is-turn" : ""}`}
        onPointerDown={turn ? (e) => { grip.current = [e.clientX, e.clientY]; e.currentTarget.setPointerCapture(e.pointerId); } : undefined}
        onPointerMove={turn ? (e) => {
          const g = grip.current;
          if (!g || !cams[cam.current][1]) return;
          off.current = { yaw: off.current.yaw + (e.clientX - g[0]) * 0.35, tilt: Math.max(-60, Math.min(70, off.current.tilt + (e.clientY - g[1]) * 0.25)) };
          grip.current = [e.clientX, e.clientY];
        } : undefined}
        onPointerUp={turn ? () => { grip.current = null; } : undefined}
        onPointerCancel={turn ? () => { grip.current = null; } : undefined}
      >
        <LiveRink apiRef={api} mapRef={noMap} colors={colors} teams={teams} roster={roster} names="off" view="ice" bare />
        {!turn || cams[shown.cam][1] ? <span className="lg-room__tag">{tag}</span> : null}
        {children}
      </div>
      <div className="lg-room__cams" role="group" aria-label="Camera">
        {cams.map(([name], i) => (
          <button key={name} type="button" aria-pressed={shown.cam === i} onClick={() => set({ cam: i })}>
            {name}
          </button>
        ))}
      </div>
      <div className="lg-room__deck">
        <button type="button" onClick={() => step(-1)} aria-label="Back one frame">
          −1
        </button>
        <button
          type="button"
          className="is-play"
          onClick={() => {
            if (!run.current && head.current >= last - 0.05) head.current = 0;
            loop.current = 9;
            set({ run: !run.current });
          }}
        >
          {shown.run ? "Stop" : "Play"}
        </button>
        <button type="button" onClick={() => step(1)} aria-label="Forward one frame">
          +1
        </button>
        <span className="lg-room__bar">
          <input ref={bar} type="range" min="0" max={last} step="0.02" defaultValue="0" aria-label="Move through the replay" onChange={(e) => go(Number(e.target.value))} />
          <i style={{ left: `${(keyT / last) * 100}%` }} />
        </span>
        <button type="button" aria-pressed={shown.rate < 1} aria-label="Slow motion" onClick={() => set({ rate: rate.current < 1 ? 1 : 0.25 })}>
          Slow
        </button>
        <button type="button" className="is-key" onClick={() => go(keyT)}>
          Key<span> moment</span>
        </button>
      </div>
    </div>
  );
}

