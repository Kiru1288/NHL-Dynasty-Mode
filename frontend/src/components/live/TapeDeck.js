import React, { useEffect, useRef } from "react";
import { TAPE_CAMS, TAPE_RATES } from "./tape";

/** The replay controls. They take the place of the game controls while the game waits. The loop moves the tape; this only
 *  steers it (`ctl`) and shows where it is (`tape()`), so nothing re-renders sixty times a second. */
export default function TapeDeck({ tape, ctl, look, colors, clockOf }) {
  const bar = useRef(null);
  const clock = useRef(null);
  const ago = useRef(null);
  const open = tape();
  useEffect(() => {
    let id = 0;
    const tick = () => {
      const R = tape();
      if (R) {
        if (bar.current) {
          bar.current.value = String(R.t);
          bar.current.style.setProperty("--at", `${((R.t - R.from) / (R.to - R.from)) * 100}%`);
        }
        if (clock.current && R.gc !== undefined) clock.current.textContent = clockOf(R.gc);
        const s = Math.round(R.to - R.t);
        if (ago.current) ago.current.textContent = s < 1 ? "Live moment" : `${s} sec ago`;
      }
      id = requestAnimationFrame(tick);
    };
    id = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(id);
  }, [tape, clockOf]);
  if (!open) return null;
  const span = open.to - open.from;
  return (
    <footer className="lg-tape" aria-label="Instant replay">
      <div className="lg-tape__line">
        <b ref={clock} className="lg-tape__clock" />
        <span className="lg-tape__bar">
          <input
            ref={bar}
            type="range"
            min={open.from}
            max={open.to}
            step="0.05"
            defaultValue={open.t}
            aria-label="Move through the replay"
            onChange={(e) => ctl.seek(Number(e.target.value))}
            onPointerUp={(e) => e.currentTarget.blur()}
          />
          {open.moments.map((m) => (
            <i key={m.key} className={m.type === "goal" ? "is-goal" : ""} style={{ left: `${((m.at - open.from) / span) * 100}%` }} />
          ))}
        </span>
        <span ref={ago} className="lg-tape__ago" />
      </div>
      <div className="lg-tape__keys">
        <div className="lg-tape__run">
          <button type="button" onClick={() => ctl.seek(tape().t - 5, true)} title="Back 5 seconds">−5s</button>
          <button type="button" onClick={() => ctl.step(-1)} title="Back a touch (left arrow)" aria-label="Back one step">◀</button>
          <button type="button" className="is-play" onClick={ctl.toggle} title="Play or stop (Space)">{look.run ? "Stop" : "Play"}</button>
          <button type="button" onClick={() => ctl.step(1)} title="On a touch (right arrow)" aria-label="Forward one step">▶</button>
        </div>
        <div className="lg-tape__set" role="radiogroup" aria-label="Replay speed">
          {TAPE_RATES.map(([r, label]) => (
            <button key={r} type="button" role="radio" aria-checked={look.rate === r} onClick={() => ctl.rate(r)}>{label}</button>
          ))}
        </div>
        <div className="lg-tape__set" role="radiogroup" aria-label="Replay camera">
          {TAPE_CAMS.map(([k, label]) => (
            <button key={k} type="button" role="radio" aria-checked={look.cam === k} onClick={() => ctl.cam(k)}>{label}</button>
          ))}
        </div>
        <div className="lg-tape__moments">
          {open.moments.slice(-5).map((m) => (
            <button key={m.key} type="button" className={m.type === "goal" ? "is-goal" : ""} style={{ borderLeftColor: colors[m.side]?.kit }} onClick={() => ctl.jump(m.at - 4)} title="Show this again">
              <b>{m.word}</b> {m.who}
            </button>
          ))}
        </div>
        <button type="button" className="lg-tape__exit" onClick={ctl.close} title="Back to the game (R or Esc)">Back to game</button>
      </div>
    </footer>
  );
}
