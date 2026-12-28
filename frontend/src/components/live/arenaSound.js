/** What the building plays and says: a goal song for every club, and the voice over the loudspeakers. Everything is
    made on the spot from the club's name, so there are no files and nobody else's music. */

const seedOf = (s) => [...String(s || "HOME")].reduce((h, c) => Math.imul(h ^ c.charCodeAt(0), 16777619) >>> 0, 2166136261);
const hz = (semi) => 440 * 2 ** ((semi - 9) / 12);

/** Four chords, a beat and a shout-along line: always the same for a club, different from the next one. */
export function songFor(team) {
  const s = seedOf(team);
  const pick = (list, k) => list[(s >>> k) % list.length];
  return {
    bpm: 126 + ((s >>> 3) % 7) * 4,
    root: -17 + ((s >>> 7) % 9),
    chords: pick([[0, 5, 7, 5], [0, 7, 9, 5], [0, 0, 5, 7], [9, 5, 0, 7], [0, 10, 5, 0], [0, 3, 5, 10]], 11),
    hook: pick([
      [0, 0, 4, 7, 7, 4, 7, -1], [7, 7, 9, 7, 4, 0, 4, -1], [0, 4, 7, 12, -1, 12, 9, 7], [12, 12, -1, 12, 9, 7, 9, -1],
      [7, -1, 7, 9, 12, -1, 9, 7], [0, 2, 4, -1, 4, 7, 4, -1], [12, 9, 7, 9, 12, 12, 12, -1],
    ], 15),
    lead: pick(["square", "sawtooth", "square"], 19),
    stomp: pick([[0, 2, 4, 6], [0, 1, 4, 5], [0, 3, 4, 7]], 21),
  };
}

/** Plays the song into `out` for about `sec` seconds. Returns a stop function. */
export function playGoalSong(ctx, out, team, delay = 2.6, sec = 13) {
  const song = songFor(team);
  const bus = ctx.createGain();
  const lp = ctx.createBiquadFilter();                 // arena speakers: no fizz
  lp.type = "lowpass";
  lp.frequency.value = 3400;
  const echo = ctx.createDelay(0.5);
  const back = ctx.createGain();
  echo.delayTime.value = 0.21;
  back.gain.value = 0.24;
  bus.connect(lp);
  lp.connect(out);
  lp.connect(echo);
  echo.connect(back);
  back.connect(out);
  const t0 = ctx.currentTime + delay;
  bus.gain.setValueAtTime(0, ctx.currentTime);
  bus.gain.setValueAtTime(0.5, t0);
  bus.gain.setValueAtTime(0.5, t0 + sec - 1.6);
  bus.gain.linearRampToValueAtTime(0, t0 + sec);
  const live = [];
  const note = (type, f, at, dur, peak) => {
    const o = ctx.createOscillator();
    const g = ctx.createGain();
    o.type = type;
    o.frequency.value = f;
    g.gain.setValueAtTime(0.0001, at);
    g.gain.linearRampToValueAtTime(peak, at + 0.01);
    g.gain.exponentialRampToValueAtTime(0.0008, at + dur);
    o.connect(g);
    g.connect(bus);
    o.start(at);
    o.stop(at + dur + 0.03);
    live.push(o);
    return o;
  };
  const hiss = ctx.createBuffer(1, Math.floor(ctx.sampleRate * 0.16), ctx.sampleRate);
  const d = hiss.getChannelData(0);
  for (let i = 0; i < d.length; i += 1) d[i] = (Math.random() * 2 - 1) * (1 - i / d.length) ** 3;
  const clap = (at, peak) => {
    const n = ctx.createBufferSource();
    const f = ctx.createBiquadFilter();
    const g = ctx.createGain();
    n.buffer = hiss;
    f.type = "bandpass";
    f.frequency.value = 1700;
    g.gain.value = peak;
    n.connect(f);
    f.connect(g);
    g.connect(bus);
    n.start(at);
    live.push(n);
  };
  const step = 30 / song.bpm;                          // eighth notes
  for (let i = 0; i * step < sec; i += 1) {
    const at = t0 + i * step;
    const bar = Math.floor(i / 8);
    const chord = song.chords[bar % 4];
    if (song.stomp.includes(i % 8)) {
      const k = note("sine", 150, at, 0.2, 0.55);
      k.frequency.exponentialRampToValueAtTime(46, at + 0.13);
    }
    if (i % 4 === 2) clap(at, 0.55);
    note("sawtooth", hz(song.root + chord - 12), at, step * 0.9, 0.2);
    if (i % 2 === 0) [0, 7, 12].forEach((x) => note("sawtooth", hz(song.root + chord + x), at, step * 1.7, 0.07));
    const h = song.hook[i % 8];
    if (h >= 0) note(song.lead, hz(song.root + 12 + h), at, step * 0.92, 0.13);
  }
  return () => {
    bus.gain.cancelScheduledValues(ctx.currentTime);
    bus.gain.setTargetAtTime(0, ctx.currentTime, 0.25);
    setTimeout(() => live.forEach((o) => {
      try {
        o.stop();
      } catch {
        /* already over */
      }
    }), 1200);
  };
}

const nth = (n) => {
  const v = n % 100;
  return `${n}${v >= 11 && v <= 13 ? "th" : ["th", "st", "nd", "rd"][n % 10] || "th"}`;
};
const PER = { 1: "first period", 2: "second period", 3: "third period", 4: "overtime" };
const CALLS = { delay: "delay of game", too_many_men: "too many men on the ice", high_sticking: "high-sticking", cross_checking: "cross-checking" };
/** Time into the period, the way it is read out in a rink. */
const timeOf = (e) => {
  const [m, s] = String(e.clock || "0:00").split(":").map(Number);
  const into = Math.max(0, (Number(e.period) >= 4 ? 300 : 1200) - (m * 60 + s));
  return `${Math.floor(into / 60)}:${String(Math.round(into % 60)).padStart(2, "0")}`;
};

/** The words over the loudspeakers for this event, or null. */
export function announce(e, teams, numberOf) {
  const place = (s) => teams?.[s]?.city || teams?.[s]?.name || teams?.[s]?.abbr || "";
  const m = e.meta || {};
  if (e.type === "goal") {
    const n = Number(m.season_goals) || 0;
    const no = e.shooter_number ? `number ${e.shooter_number}, ` : "";
    const helpers = (e.assist_names || []).filter(Boolean);
    const by = helpers.length ? ` Assisted by ${helpers.join(" and ")}.` : " Unassisted.";
    return `${place(e.side)} goal${e.side === "home" ? "!" : "."} ${n > 1 ? `The ${nth(n)} of the season, scored` : "Scored"} by ${no}${e.shooter_name}.${by} Time of the goal, ${timeOf(e)} of the ${PER[e.period] || "period"}.`;
  }
  if (e.type === "penalty" && !m.fight) {
    const no = numberOf?.(m.player_id);
    if (m.infraction === "too_many_men") return `${place(e.side)} bench penalty. Two minutes for too many men on the ice, served by ${no ? `number ${no}, ` : ""}${m.player_name || ""}.`;
    return `${place(e.side)} penalty. ${no ? `Number ${no}, ` : ""}${m.player_name || ""}. ${Number(m.minutes) === 4 ? "Four" : Number(m.minutes) === 5 ? "Five" : "Two"} minutes for ${CALLS[m.infraction] || String(m.infraction || "a minor").replace(/_/g, " ")}.`;
  }
  if (e.type === "penalty_shot") return `${place(e.side)} have been awarded a penalty shot.`;
  if (e.type === "review") return m.won ? "After review, there is no goal. The score has been corrected." : "After review, the goal stands.";
  return null;
}

/* ---------- the crowd singing ---------- */
const MOUTH = [
  [/ea|ee|ie|y$/, [330, 2250]], [/ay|ai|a.e/, [480, 1950]], [/oo|ew|ue|u.e/, [330, 950]], [/ou|ow/, [620, 1050]],
  [/o/, [470, 860]], [/a/, [730, 1250]], [/e/, [560, 1800]], [/i/, [420, 2000]], [/u/, [620, 1200]],
];
const mouthOf = (s) => (MOUTH.find(([re]) => re.test(s)) || [0, [520, 1100]])[1];
const beats = (w) => w.toLowerCase().replace(/e$|es$/, (x) => (w.length > 4 ? x.replace("e", "") : x)).match(/[^aeiouy]*[aeiouy]+[^aeiouy]*(?![aeiouy])/g) || [w.toLowerCase()];

/** Where every shouted syllable falls. "Go X go" is three even shouts and a breath; "Let's go X" is answered by the clap. */
export function chantScore(text) {
  const words = String(text || "").replace(/[^A-Za-z' ]/g, " ").split(/\s+/).filter(Boolean);
  if (!words.length) return { say: [], clap: [], len: 0 };
  const B = 0.56;
  const say = [];
  const put = (w, at, dur, up) => beats(w).forEach((x, i, all) => say.push({ at: at + (dur / all.length) * i, dur: dur / all.length, mouth: mouthOf(x), up }));
  if (/^go$/i.test(words[0]) && /^go$/i.test(words[words.length - 1]) && words.length > 2) {
    put("go", 0, B, 2);
    put(words.slice(1, -1).join(""), B, B, 0);
    put("go", 2 * B, B * 1.2, 2);
    return { say, clap: [], len: 4 * B };
  }
  if (/^let'?s$/i.test(words[0])) {
    put("lets", 0, B / 2, 0);
    put("go", B / 2, B / 2, 2);
    put(words.slice(2).join(""), B, B, 0);
    return { say, clap: [2, 2.5, 3, 3.25, 3.5].map((k) => k * B), len: 4 * B };
  }
  let t = 0;
  words.forEach((w) => {
    const d = Math.max(0.3, beats(w).length * 0.26);
    put(w, t, d, 1);
    t += d + 0.04;
  });
  return { say, clap: [], len: t + 0.5 };
}

/** Thousands of voices, never quite together: detuned throats and breath through one moving mouth. */
export function singChant(ctx, out, text, { times = 4, loud = 0.3, side = "home" } = {}) {
  const score = chantScore(text);
  if (!score.say.length) return () => {};
  const t0 = ctx.currentTime + 0.08;
  const end = t0 + score.len * times + 0.4;
  const master = ctx.createGain();
  master.gain.value = 1;
  const pan = ctx.createStereoPanner ? ctx.createStereoPanner() : null;
  if (pan) {
    pan.pan.value = side === "away" ? 0.55 : 0; // the visitors sit together, up in one corner
    master.connect(pan);
    pan.connect(out);
  } else master.connect(out);
  const live = [];
  const len = Math.floor(ctx.sampleRate * 1.5);
  const buf = ctx.createBuffer(1, len, ctx.sampleRate);
  const d = buf.getChannelData(0);
  for (let i = 0; i < len; i += 1) d[i] = Math.random() * 2 - 1;
  const groups = side === "away" ? 3 : 5;
  for (let g = 0; g < groups; g += 1) {
    const late = 0.02 + Math.random() * 0.09;
    const env = ctx.createGain();
    env.gain.value = 0;
    env.connect(master);
    const f = [0, 1].map((k) => {
      const b = ctx.createBiquadFilter();
      b.type = "bandpass";
      b.Q.value = k ? 5 : 4;
      const a = ctx.createGain();
      a.gain.value = k ? 0.5 : 1;
      b.connect(a);
      a.connect(env);
      return b;
    });
    const src = [];
    for (let i = 0; i < 4; i += 1) {
      const o = ctx.createOscillator();
      o.type = "sawtooth";
      const vol = ctx.createGain();
      vol.gain.value = 0.2;
      o.connect(vol);
      f.forEach((b) => vol.connect(b));
      o.start(t0);
      o.stop(end);
      src.push([o, (i % 3 === 2 ? 236 : 128) * (0.93 + Math.random() * 0.15)]);
      live.push(o);
    }
    const air = ctx.createBufferSource();
    air.buffer = buf;
    air.loop = true;
    const breath = ctx.createGain();
    breath.gain.value = 0.5;
    air.connect(breath);
    f.forEach((b) => breath.connect(b));
    air.start(t0);
    air.stop(end);
    live.push(air);
    for (let r = 0; r < times; r += 1) {
      const swell = loud * (r === 0 ? 0.55 : r === times - 1 ? 0.8 : 1) / groups * 2.4;
      score.say.forEach((x) => {
        const a = t0 + r * score.len + x.at + late;
        env.gain.setTargetAtTime(swell, a, 0.035);
        env.gain.setTargetAtTime(swell * 0.08, a + x.dur * 0.72, 0.05);
        f[0].frequency.setTargetAtTime(x.mouth[0], a, 0.03);
        f[1].frequency.setTargetAtTime(x.mouth[1], a, 0.03);
        src.forEach(([o, base]) => {
          o.frequency.setTargetAtTime(base * 2 ** (x.up / 12), a, 0.03);
          o.frequency.setTargetAtTime(base * 2 ** ((x.up - 1.5) / 12), a + x.dur * 0.6, 0.08);
        });
      });
      if (g < 3) {
        score.clap.forEach((c) => {
          for (let k = 0; k < 3; k += 1) {
            const at = t0 + r * score.len + c + late * 0.5 + Math.random() * 0.035;
            const s = ctx.createBufferSource();
            s.buffer = buf;
            const h = ctx.createBiquadFilter();
            h.type = "bandpass";
            h.frequency.value = 1100 + Math.random() * 900;
            h.Q.value = 1.1;
            const v = ctx.createGain();
            v.gain.setValueAtTime(loud * 0.5, at);
            v.gain.exponentialRampToValueAtTime(0.0006, at + 0.09);
            s.connect(h);
            h.connect(v);
            v.connect(master);
            s.start(at, Math.random());
            s.stop(at + 0.1);
            live.push(s);
          }
        });
      }
    }
    env.gain.setTargetAtTime(0, end - 0.3, 0.08);
  }
  return () => {
    master.gain.setTargetAtTime(0, ctx.currentTime, 0.15);
    setTimeout(() => live.forEach((o) => {
      try {
        o.stop();
      } catch {
        /* already done */
      }
    }), 700);
  };
}

/** The warm-up tape: a driving beat, a growling bass and a riff in a minor key, written for this. Runs until it is stopped. */
export function hypeMusic(ctx, out, { loud = 0.5, bpm = 128 } = {}) {
  const bus = ctx.createGain();
  bus.gain.setValueAtTime(0.0001, ctx.currentTime);
  bus.gain.exponentialRampToValueAtTime(loud, ctx.currentTime + 1.2);
  const hall = ctx.createBiquadFilter();
  hall.type = "lowpass";
  hall.frequency.value = 5200;
  const echo = ctx.createDelay(0.5);
  echo.delayTime.value = 0.21;
  const back = ctx.createGain();
  back.gain.value = 0.24;
  const press = ctx.createDynamicsCompressor();
  hall.connect(press);
  hall.connect(echo);
  echo.connect(back);
  back.connect(echo);
  back.connect(press);
  press.connect(bus);
  bus.connect(out);
  const dirt = ctx.createWaveShaper();
  const curve = new Float32Array(512);
  for (let i = 0; i < 512; i += 1) curve[i] = Math.tanh(((i / 255.5) - 1) * 5);
  dirt.curve = curve;
  const cab = ctx.createBiquadFilter();
  cab.type = "lowpass";
  cab.frequency.value = 2600;
  const amp = ctx.createGain();
  amp.gain.value = 0.13;
  dirt.connect(cab);
  cab.connect(amp);
  amp.connect(hall);
  const len = Math.floor(ctx.sampleRate * 0.4);
  const buf = ctx.createBuffer(1, len, ctx.sampleRate);
  const d = buf.getChannelData(0);
  for (let i = 0; i < len; i += 1) d[i] = Math.random() * 2 - 1;
  const six = 60 / bpm / 4;
  const kick = (t) => {
    const o = ctx.createOscillator();
    const g = ctx.createGain();
    o.frequency.setValueAtTime(150, t);
    o.frequency.exponentialRampToValueAtTime(42, t + 0.12);
    g.gain.setValueAtTime(0.9, t);
    g.gain.exponentialRampToValueAtTime(0.001, t + 0.26);
    o.connect(g);
    g.connect(hall);
    o.start(t);
    o.stop(t + 0.3);
  };
  const hiss = (t, f, q, v, dur) => {
    const s2 = ctx.createBufferSource();
    s2.buffer = buf;
    const b = ctx.createBiquadFilter();
    b.type = f > 5000 ? "highpass" : "bandpass";
    b.frequency.value = f;
    b.Q.value = q;
    const g = ctx.createGain();
    g.gain.setValueAtTime(v, t);
    g.gain.exponentialRampToValueAtTime(0.001, t + dur);
    s2.connect(b);
    b.connect(g);
    g.connect(hall);
    s2.start(t, Math.random() * 0.1, dur + 0.05);
  };
  const saw = (t, semi, dur, v, to = dirt, type = "sawtooth") => {
    const o = ctx.createOscillator();
    const g = ctx.createGain();
    o.type = type;
    o.frequency.value = 55 * 2 ** (semi / 12);
    g.gain.setValueAtTime(0.0001, t);
    g.gain.linearRampToValueAtTime(v, t + 0.008);
    g.gain.setValueAtTime(v, t + dur * 0.8);
    g.gain.linearRampToValueAtTime(0.0001, t + dur);
    o.connect(g);
    g.connect(to);
    o.start(t);
    o.stop(t + dur + 0.02);
  };
  const ROOT = [0, 0, 8, 10, 0, 0, 5, 7]; // one per bar
  const RIFF = [12, null, 12, 15, null, 12, 17, null, 12, null, 19, null, 17, 15, null, 10];
  let step = 0;
  let at = ctx.currentTime + 0.1;
  const id = setInterval(() => {
    if (ctx.state === "closed") return;
    if (at < ctx.currentTime) at = ctx.currentTime + 0.05;
    while (at < ctx.currentTime + 0.5) {
      const k = step % 16;
      const bar = Math.floor(step / 16);
      const root = ROOT[bar % 8];
      const full = bar % 16 >= 2;
      const drop = bar % 16 === 15 && k >= 8;
      if (k % 4 === 0 && !drop) kick(at);
      if (k === 10 && full) kick(at);
      if (k % 8 === 4 && full) hiss(at, 1900, 0.8, 0.55, 0.2);
      if (drop) hiss(at, 1700, 0.8, 0.2 + (k - 8) * 0.05, 0.09);
      if (k % 2 === 0) hiss(at, 8200, 0.7, k % 4 === 2 ? 0.16 : 0.07, k % 4 === 2 ? 0.1 : 0.03);
      saw(at, root - 12 + (k % 8 === 6 ? 12 : 0), six * 0.86, 0.5, hall, "square");
      if (full && (k === 0 || k === 3 || k === 6 || k === 10 || k === 12)) [0, 7, 12].forEach((n) => saw(at, root + n, six * (k === 12 ? 3.4 : 1.7), 0.34));
      if (bar % 16 >= 8 && RIFF[k] !== null) saw(at, RIFF[k] + 12, six * 1.3, 0.11, hall, "square");
      step += 1;
      at += six;
    }
  }, 120);
  return (fade = 1.2) => {
    clearInterval(id);
    const t = ctx.currentTime;
    bus.gain.cancelScheduledValues(t);
    bus.gain.setTargetAtTime(0, t, fade / 3);
    setTimeout(() => {
      try {
        bus.disconnect();
      } catch {
        /* gone already */
      }
    }, fade * 1400 + 200);
  };
}
