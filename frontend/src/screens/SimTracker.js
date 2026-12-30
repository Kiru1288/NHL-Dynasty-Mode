import useAiBooth from "./useAiBooth";
import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { teamPalette } from "../components/boxscore/BoxScoreArcade";
import PlayerHeadshot from "../components/PlayerHeadshot";
import LiveRink, { MEN_KEY } from "../components/live/LiveRink";
import CoachBoard from "../components/live/CoachBoard";
import Interlude from "../components/live/Interlude";
import { FinalCard, Intermission, PregameShow, seriesLine, ShootoutBoard, WhistleCard, ShootoutPick, ChallengeCard, KickReview, ArgueBar } from "../components/live/LiveCards";
import { announce, hypeMusic, playGoalSong, singChant } from "../components/live/arenaSound";
import TapeDeck from "../components/live/TapeDeck";
import { TAPE_BACK, netCam, openTape, runTape } from "../components/live/tape";
import TeamMark from "../components/live/TeamMark";
import { SPEEDS, WATCH_MODES, calmBefore, findRushes, nextJump, speedName, stillTrue, trimStop } from "../components/live/liveReel";
import "../styles/live-game.css";
import { baseURL, getFranchiseSessionId } from "../services/api";
import {
  liveAdvance,
  liveCommit,
  liveCoach,
  liveEvents,
  livePause,
  liveResume,
  liveStart,
  liveState,
  liveTtsStatus,
  liveTtsUrl,
  liveTtsVoices,
  gmOfficeAction,
} from "../services/franchiseService";

/* ==========================================================================
   Live game sim screen (contract v2 + v3 presentation time).
   The server simulates ahead and returns a dense motion track; this screen
   buffers it and plays it back on its own requestAnimationFrame clock. The
   playback head (not the server) drives the clock, score, plays, commentary
   and alerts the viewer sees. The rink itself is a canvas (components/live)
   that the loop paints directly. If the server sends no `motion`, playback
   falls back to the server clock and whatever tracking frames the snapshot has.
   ========================================================================== */

// 1x is true speed. How long a game takes is a separate choice: see WATCH_MODES in liveReel.js.
const WATCH_KEY = "nhl.live.watch";
const REPLAY_KEY = "nhl.live.replays";
const FULLRINK_KEY = "nhl.live.fullRink";
const ANGLE_KEY = "nhl.live.angle";
const MUTED_KEY = "nhl.live.muted";
// Buffer kept ahead of the playback head (presentation seconds) and chunk size asked per /advance
// (game seconds). Both grow with speed so 4x / 8x never starve; a cut has to look further ahead to know what to skip.
const bufferMin = (speed, watch) => Math.max(watch === "full" ? 8 : 34, 3 * speed);
const chunkSec = (speed, watch) => Math.max(watch === "full" ? 16 : 24, 8 * speed);
const FETCH_GAP_MS = 150;
const CLIP_WAIT_MS = 2600; // how long a line waits for its clip after it is due
const REPLAY_RATE = 0.5;
// Spoken commentary uses the browser's speech voices (or neural clips when the local voice worker is running).
const BROWSER_VOICE = true;
/** Said more slowly and heard later than a play call: stories, and the voice over the loudspeakers. */
const LONG_LINE = new Set(["story", "pa"]);
const TALE = new Set(["story", "color", "filler", "reset", "banter"]);   // what the booth drops when a chance comes
const STOP_PHASES = new Set(["stoppage", "fight", "offside", "icing", "penalty", "goal", "intermission"]);
const STOP_LABEL = {
  offside: "Offside",
  icing: "Icing",
  frozen: "Frozen puck",
  out_of_play: "Out of play",
  // Backend reason codes (live_motion.py)
  freeze: "Frozen puck",
  out: "Out of play",
  glass: "Over the glass",
  waved_off: "Icing waved off",
  goal: "Goal",
  penalty: "Penalty",
  hand_pass: "Hand pass",
  high_stick: "High stick",
  intermission: "End of period",
  opening: "Opening faceoff",
};
const LANG_KEY = "nhl.live.commentaryLang";
const SOUND_KEY = "nhl.live.sound";
const FALLBACK_LANGS = [
  { code: "en", label: "English" },
  { code: "fr", label: "Français" },
  { code: "es", label: "Español" },
  { code: "de", label: "Deutsch" },
  { code: "sv", label: "Svenska" },
];
const VOICE_PREFS = {
  en: ["en-US", "en-CA", "en-GB"],
  fr: ["fr-CA", "fr-FR"],
  es: ["es-ES", "es-MX"],
  de: ["de-DE"],
  sv: ["sv-SE"],
};
// Broadcast pace: play-by-play callers talk fast. These are multiplied by the user's voice-speed setting.
const PROFILE_VOICE = {
  hype: { rate: 1.3, pitch: 1.14 },
  build: { rate: 1.24, pitch: 1.06 },
  calm: { rate: 1.16, pitch: 1 },
  somber: { rate: 1.02, pitch: 0.92 },
};
// Voices that sound human (Edge "Online (Natural)", Chrome "Google …", macOS premium/enhanced).
const NATURAL_RE = /natural|neural|online|google|premium|enhanced|wavenet/i;
// Words that get a lift when they appear in a phrase — the "call" words of a broadcast.
const EMPH_WORDS = {
  en: /\b(scores?|goal|what a|stopped|denied|robbed|big save|breakaway|empty net|overtime)\b/i,
  fr: /(^but\b|\bcompte\b|quel arrêt|arrêt|échappée|filet désert|prolongation)/i,
  es: /(gol|atajada|paradón|escapada|portería vacía|prórroga)/i,
  de: /(\btor\b|parade|alleingang|leeres tor|verlängerung)/i,
  sv: /(\bmål\b|räddning|friläge|tom kasse|förlängning)/i,
};
function hash01(str) {
  let h = 2166136261;
  const t = String(str);
  for (let i = 0; i < t.length; i += 1) h = Math.imul(h ^ t.charCodeAt(i), 16777619);
  return ((h >>> 0) % 1000) / 1000;
}
const clampN = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
/**
 * Break a line into breath phrases and give each its own rate/pitch so it sounds spoken, not read:
 * call words lift, the opening of a hype call jumps, the last phrase drops into a cadence, and a small
 * per-phrase jitter stops the flat robot rhythm. Each phrase becomes its own utterance (natural pauses).
 */
function prosodyChunks(text, { profile, speaker, lang, rateMul, sameVoice, seed }) {
  const raw = String(text || "")
    .split(/(?<=[.!?;,])\s+/)
    .map((x) => x.trim())
    .filter(Boolean);
  const parts = [];
  for (const seg of raw) {
    if (parts.length && (seg.length < 4 || parts[parts.length - 1].length < 4)) parts[parts.length - 1] += ` ${seg}`;
    else parts.push(seg);
  }
  const base = PROFILE_VOICE[profile] || PROFILE_VOICE.calm;
  const color = speaker === "color";
  const emphRe = EMPH_WORDS[String(lang || "en").split("-")[0]] || EMPH_WORDS.en;
  return parts.map((seg, i) => {
    let rate = base.rate * rateMul * (color ? 0.93 : 1);
    let pitch = base.pitch * (color && sameVoice ? 0.82 : 1);
    let volume = color ? 0.9 : 1;
    const exclaim = /!$/.test(seg);
    if (exclaim || emphRe.test(seg)) {
      pitch *= exclaim ? 1.14 : 1.07;
      rate *= 0.96; // stretch the call word slightly
      volume = 1;
    }
    if (i === 0 && profile === "hype") {
      pitch *= 1.08;
      rate *= 1.05;
    }
    if (i === parts.length - 1 && parts.length > 1 && !exclaim) {
      pitch *= 0.95; // falling cadence at the end of a thought
      rate *= 0.97;
    }
    if (/\b(one|two|three|four|five|six|seven|eight|nine|ten|un|deux|trois|uno|dos|tres|eins|zwei|drei|ett|två|tre)\b/i.test(seg)) {
      rate *= 0.95; // say the score clearly
    }
    const j = hash01(`${seed}:${i}`) - 0.5;
    rate *= 1 + j * 0.06;
    pitch *= 1 - j * 0.06;
    return { text: seg, rate: clampN(rate, 0.6, 2), pitch: clampN(pitch, 0.5, 2), volume };
  });
}
const STALE_MS = 5000;
const UTTER_TIMEOUT_MS = 12000;
const WATCHDOG_MS = 10000;
const MAX_EVENTS = 500;
const MAX_LINES = 120;

const TACTICS = [
  { key: "forecheck", label: "Forecheck", opts: [["passive", "sit back"], ["balanced", "normal"], ["aggressive", "send two"]] },
  { key: "defense", label: "Defencemen", opts: [["passive", "protect the net"], ["balanced", "normal"], ["aggressive", "pinch in"]] },
  { key: "breakout", label: "Breakout", opts: [["passive", "off the boards"], ["balanced", "short passes"], ["aggressive", "long passes"]] },
  { key: "shot_selection", label: "Shooting", opts: [["passive", "wait for a good one"], ["balanced", "normal"], ["aggressive", "shoot on sight"]] },
];
const SPECIAL = [
  { key: "pp_style", label: "Power play", opts: [["passive", "set it up"], ["aggressive", "shoot early"]] },
  { key: "pk_style", label: "Penalty kill", opts: [["passive", "hold the box"], ["aggressive", "pressure"]] },
];
/* what a tip from the bench is good for, and what its button says */
const ALERT_WHY = {
  timeout: "A timeout stops their run and gives your five a rest.",
  next_line: "Fresh legs win the next race to the puck.",
  pull_goalie: "Six skaters give you the extra man in front.",
  blender: "New linemates can wake a flat bench up.",
  bench_player: "Someone else can take those minutes.",
  change_goalie: "A new face in net can settle everybody down.",
  shorten_bench: "Your best players see more ice.",
};
const ALERT_DO = { timeout: "Call timeout", next_line: "Send fresh legs", pull_goalie: "Pull the goalie", bench_player: "Sit them down", change_goalie: "Change the goalie" };
const KIND_LABEL = {
  roll_lines: "Roll lines",
  shorten_bench: "Shorten bench",
  next_line: "Next line",
  bench_player: "Bench player",
  pull_goalie: "Pull goalie",
  timeout: "Timeout",
  tactics: "Tactics",
  open_lines: "Open lines",
  blender: "Shuffle lines",
  shootout_order: "Shootout order",
  swap_players: "Players swapped",
  special_units: "Special teams unit changed",
  change_goalie: "Goalie change",
};

/* ---------- helpers ---------- */
const num = (v, d = 0) => {
  const n = Number(v);
  return Number.isFinite(n) ? n : d;
};
const has = (v) => v !== undefined && v !== null && v !== "";
const upper = (s) => String(s || "").toUpperCase();
const errMsg = (e, fb) => {
  const d = e?.response?.data?.detail;
  if (typeof d === "string") return d;
  return d?.message || e?.message || fb;
};
function mmss(sec) {
  const s = Math.max(0, Math.ceil(num(sec) - 1e-6));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}
function periodName(p) {
  const n = num(p, 1);
  if (n === 1) return "1st";
  if (n === 2) return "2nd";
  if (n === 3) return "3rd";
  if (n === 4) return "OT";
  if (n === 5) return "SO";
  return `P${n}`;
}
function hexRgb(hex) {
  const h = String(hex || "").replace("#", "").trim();
  const f = h.length === 3 ? h.split("").map((c) => c + c).join("") : h.slice(0, 6);
  const n = parseInt(f, 16);
  if (!/^[0-9a-f]{6}$/i.test(f) || !Number.isFinite(n)) return null;
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}
function luminance(hex) {
  const c = hexRgb(hex);
  if (!c) return 0.3;
  return (0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]) / 255;
}
/** Weighted RGB distance ("redmean"), 0..~765. */
function colorDist(a, b) {
  const A = hexRgb(a);
  const B = hexRgb(b);
  if (!A || !B) return 999;
  const rm = (A[0] + B[0]) / 2;
  const dr = A[0] - B[0];
  const dg = A[1] - B[1];
  const db = A[2] - B[2];
  return Math.sqrt((2 + rm / 256) * dr * dr + 4 * dg * dg + (2 + (255 - rm) / 256) * db * db);
}
function darken(hex, f) {
  const c = hexRgb(hex);
  if (!c) return "#0b1844";
  return `#${c.map((v) => Math.round(v * (1 - f)).toString(16).padStart(2, "0")).join("")}`;
}
const inkOn = (hex) => (luminance(hex) > 0.58 ? "#071233" : "#ffffff");
function teamColors(card) {
  const own = card?.look?.colors;
  const c = own ? [own.primary, own.secondary, own.accent].filter(Boolean) : Array.isArray(card?.colors) ? card.colors.filter(Boolean) : [];
  const pal = teamPalette(card || {});
  return { primary: c[0] || pal.primary || "#0b1844", secondary: c[1] || pal.secondary || "#ffe7c4", tertiary: c[2] || null };
}
/**
 * Kits: home wears its dark primary; away wears white trimmed in its primary.
 * If the away trim is too light to read on white, or too close to the home
 * kit, fall back to the away secondary. `id` is the one colour each team uses
 * everywhere in the UI (scorebug, markers, plays, stats, momentum).
 */
function kitColors(teams) {
  const h = teamColors(teams?.home);
  const a = teamColors(teams?.away);
  let homeKit = h.primary;
  if (luminance(homeKit) > 0.55) homeKit = luminance(h.secondary) <= 0.55 ? h.secondary : darken(homeKit, 0.5);
  // Away trim must read on white AND differ from the home kit (DET red vs OTT red -> not red/red).
  const bad = (c) => !hexRgb(c) || luminance(c) > 0.5 || colorDist(c, homeKit) < 150;
  const awayTrim = [a.primary, a.secondary, a.tertiary, darken(a.primary, 0.55), "#0b1844"].find((c) => c && !bad(c)) || "#0b1844";
  // On the ice each club wears the uniform designed in Franchise Identity. Two dark (or two light) sweaters never meet.
  const plain = (c, dark) => ({ body: dark ? c.primary : "#ffffff", sleeve: dark ? c.primary : "#ffffff", shoulder: c.primary, stripe_color: dark ? c.secondary : c.primary, stripe_accent: c.secondary, stripe: "double", number_color: dark ? "#ffffff" : c.primary });
  const hu = { ...(teams?.home?.look?.uniforms?.home || plain(h, true)), primary: teams?.home?.look?.colors?.primary || h.primary };
  let au = teams?.away?.look?.uniforms?.away || plain(a, false);
  if (colorDist(au.body, hu.body) < 130) au = luminance(hu.body) > 0.6 ? teams?.away?.look?.uniforms?.home || plain(a, true) : plain(a, false);
  au = { ...au, primary: teams?.away?.look?.colors?.primary || a.primary };
  // chip = how each team is painted in UI: home = dark kit fill; away = white fill, trim ink + trim outline.
  return {
    home: { ...h, uniform: hu, kit: homeKit, kitInk: inkOn(homeKit), trim: "#071233", id: homeKit, idInk: inkOn(homeKit), card: { "--st-bg": homeKit, "--st-fg": inkOn(homeKit), "--st-line": "rgba(255,255,255,.35)" }, chip: { "--st-bg": homeKit, "--st-fg": inkOn(homeKit), "--st-line": "#071233" } },
    away: { ...a, uniform: au, kit: "#fbfbf6", kitInk: awayTrim, trim: awayTrim, id: awayTrim, idInk: inkOn(awayTrim), card: { "--st-bg": awayTrim, "--st-fg": inkOn(awayTrim), "--st-line": "rgba(255,255,255,.35)" }, chip: { "--st-bg": "#fbfbf6", "--st-fg": awayTrim, "--st-line": awayTrim } },
  };
}
const otherSide = (s) => (s === "home" ? "away" : s === "away" ? "home" : null);
function readLang() {
  try {
    return window.localStorage.getItem(LANG_KEY) || "en";
  } catch {
    return "en";
  }
}
function writeLang(code) {
  try {
    window.localStorage.setItem(LANG_KEY, code);
  } catch {
    /* storage blocked */
  }
}
function readSoundPrefs() {
  try {
    const raw = JSON.parse(window.localStorage.getItem(SOUND_KEY) || "{}");
    // The announcers have their own level. An old save only had one for everything, so they start at full.
    return { crowd: raw.crowd !== false, voice: raw.voice !== false, volume: Number.isFinite(raw.voiceVolume) ? raw.volume : 0.5, voiceVolume: Number.isFinite(raw.voiceVolume) ? raw.voiceVolume : 1 };
  } catch {
    return { crowd: true, voice: true, volume: 0.5, voiceVolume: 1 };
  }
}
function writeSoundPrefs(p) {
  try {
    window.localStorage.setItem(SOUND_KEY, JSON.stringify(p));
  } catch {
    /* storage blocked */
  }
}
function fmtPct(v) {
  if (!has(v)) return null;
  const n = num(v);
  if (n > 1) return `${n.toFixed(1)}%`;
  return n >= 1 ? "1.000" : `.${String(Math.round(n * 1000)).padStart(3, "0")}`;
}
/** Home attacks +x in periods 1 and 3 (contract); flipped in even periods. */
function homeAttacksRight(period) {
  return num(period, 1) % 2 === 1;
}
function clockFromT(t, otLen = 300) {
  const s = Math.max(0, num(t));
  if (s < 3600) {
    const p = Math.min(3, Math.floor(s / 1200) + 1);
    return { period: p, left: p * 1200 - s };
  }
  return { period: 4, left: Math.max(0, 3600 + otLen - s) };
}
function rankVoices(voices, code) {
  if (!Array.isArray(voices) || !voices.length) return [];
  const raw = String(code || "en").replace("_", "-");
  const base = raw.toLowerCase().split("-")[0];
  const norm = (v) => String(v?.lang || "").replace("_", "-").toLowerCase();
  const tags = [...(raw.includes("-") ? [raw.toLowerCase()] : []), ...(VOICE_PREFS[base] || [base]).map((t) => t.toLowerCase())];
  const score = (v) => {
    const l = norm(v);
    let s = tags.indexOf(l);
    s = s < 0 ? (l.split("-")[0] === base ? 50 : 999) : s * 10;
    if (s >= 999) return 999;
    // A natural/neural voice in any accent of the language beats a robotic desktop voice in the exact locale.
    if (NATURAL_RE.test(v.name || "")) s -= 60;
    return s;
  };
  return voices.filter((v) => score(v) < 999).sort((a, b) => score(a) - score(b));
}
function resolveAudioUrl(u) {
  const s = String(u || "");
  if (!s) return "";
  if (/^(https?:|blob:|data:)/i.test(s)) return s;
  if (s.startsWith("/")) return `${baseURL || ""}${s}`;
  return liveTtsUrl(s);
}
/** Presentation time of a frame / event / line: `pt` when the server sends it, else `t`. */
const ptOf = (o, d = 0) => (has(o?.pt) ? num(o.pt) : has(o?.t) ? num(o.t) : d);
function firstSentence(s, max = 90) {
  const t = String(s || "").split(/(?<=[.!?])\s/)[0] || "";
  return t.length > max ? `${t.slice(0, max - 1)}…` : t;
}
/** True when the shooter really is in alone: nobody but the goalie between him and the net, or on his back, just before the shot. */
function aloneAt(frames, e, roster) {
  const f = frames.find((x) => x._p >= num(e._p) - 0.7);
  const me = f?.p?.find((r) => String(r[0]) === String(e.shooter_id));
  if (!me || !Array.isArray(f.pk)) return false;
  const net = f.pk[0] >= 0 ? 89 : -89;
  const mine = Math.hypot(net - num(me[1]), num(me[2]));
  return !f.p.some((r) => {
    const who = roster.get(String(r[0]));
    if (!who || who.side === e.side || upper(who.pos || who.position) === "G") return false;
    return Math.hypot(net - num(r[1]), num(r[2])) < mine + 2 || Math.hypot(num(r[1]) - num(me[1]), num(r[2]) - num(me[2])) < 6;
  });
}
/** Old-style tracking frames -> v2 motion frames (fallback when `motion` is missing). */
function convertTracking(frames) {
  if (!Array.isArray(frames)) return [];
  return frames
    .filter((f) => f && has(f.t))
    .map((f) => ({
      t: num(f.t),
      ph: "play",
      pk: f.puck && has(f.puck.x) ? [num(f.puck.x), num(f.puck.y)] : null,
      c: null,
      pos: null,
      p: (Array.isArray(f.tokens) ? f.tokens : []).filter((k) => k && has(k.id)).map((k) => [k.id, num(k.x), num(k.y), k.side]),
    }));
}
function deriveStars(events) {
  const tally = new Map();
  const get = (id, name, side) => {
    const key = String(id ?? name ?? "");
    if (!key) return null;
    if (!tally.has(key)) tally.set(key, { id: key, name: name || "Unknown", side, g: 0, a: 0, sv: 0, ga: 0, goalie: false });
    const row = tally.get(key);
    if (name && row.name === "Unknown") row.name = name;
    return row;
  };
  for (const e of events) {
    if (!e || num(e.period) >= 5) continue;
    if (e.type === "goal") {
      const s = get(e.shooter_id, e.shooter_name, e.side);
      if (s) s.g += 1;
      (e.assist_ids || []).forEach((aid, i) => {
        const a = get(aid, (e.assist_names || [])[i], e.side);
        if (a) a.a += 1;
      });
      if (has(e.goalie_id) || has(e.goalie_name)) {
        const g = get(e.goalie_id, e.goalie_name, otherSide(e.side));
        if (g) {
          g.goalie = true;
          g.ga += 1;
        }
      }
    } else if (e.type === "attempt" && upper(e.outcome) === "SAVED" && (has(e.goalie_id) || has(e.goalie_name))) {
      const g = get(e.goalie_id, e.goalie_name, otherSide(e.side));
      if (g) {
        g.goalie = true;
        g.sv += 1;
      }
    }
  }
  const scored = [...tally.values()].map((r) => {
    let v = r.g * 3 + r.a * 2;
    if (r.goalie) v += r.sv * 0.12 + (r.ga === 0 && r.sv >= 15 ? 2 : 0) - r.ga * 0.4;
    const line = r.goalie ? `${r.sv} SV${r.ga === 0 && r.sv >= 15 ? " · shutout" : ""}` : `${r.g}G ${r.a}A`;
    return { ...r, v, line };
  });
  return scored.filter((r) => r.v > 0).sort((a, b) => b.v - a.v).slice(0, 3);
}


/* ==========================================================================
   Audio: two-voice booth (Web Speech API, or audio_url when provided).
   Staleness is measured in REAL time from when a line was revealed.
   Chrome stalls long utterances: a watchdog nudges pause/resume every 10 s,
   and an utterance whose onend never fires is cancelled after 12 s.
   ========================================================================== */
function readPref(key, fallback) {
  try {
    const v = window.localStorage.getItem(key);
    return v == null ? fallback : v;
  } catch {
    return fallback;
  }
}
function writePref(key, v) {
  try {
    window.localStorage.setItem(key, String(v));
  } catch {
    /* ignore */
  }
}
/** Stop talking the way a person does when he is talked over: trail off, never mid-click. */
function trailOff(a) {
  if (!a || a.paused) return;
  const v0 = a.volume;
  let n = 0;
  const src = a.src;
  const id = setInterval(() => {
    n += 1;
    if (a.src !== src || n >= 6) {
      clearInterval(id);
      if (a.src === src) a.pause();
      return;
    }
    a.volume = Math.max(0, v0 * (1 - n / 6));
  }, 25);
}
function useBooth({ enabled, volume, lang, lines, clipsRef, keepRef, neural }) {
  const synth = typeof window !== "undefined" && window.speechSynthesis ? window.speechSynthesis : null;
  const [voices, setVoices] = useState(() => {
    try {
      return synth ? synth.getVoices() : [];
    } catch {
      return [];
    }
  });
  const [current, setCurrent] = useState(null);
  const [primed, setPrimed] = useState(false);
  const [stalls, setStalls] = useState(0);
  const seenRef = useRef(new Set());
  const queueRef = useRef([]);
  const busyRef = useRef(false);
  const tokenRef = useRef(0);
  const audioRef = useRef(null);
  const killRef = useRef(null);
  const capRef = useRef(null);
  const seatsRef = useRef({ pbp: null, color: null });
  const [lastPath, setLastPath] = useState(""); // "neural" | "browser" | ""
  const cfgRef = useRef({});

  const [rateMul, setRateMulState] = useState(() => clampN(Number(readPref("st.voice.rate", "1")) || 1, 0.8, 1.5));
  const [pbpPick, setPbpPickState] = useState(() => readPref(`st.voice.pbp.${lang}`, ""));
  const [colorPick, setColorPickState] = useState(() => readPref(`st.voice.color.${lang}`, ""));
  useEffect(() => {
    setPbpPickState(readPref(`st.voice.pbp.${lang}`, ""));
    setColorPickState(readPref(`st.voice.color.${lang}`, ""));
  }, [lang]);
  const setRateMul = useCallback((v) => {
    const n = clampN(Number(v) || 1, 0.8, 1.5);
    setRateMulState(n);
    writePref("st.voice.rate", n);
  }, []);
  const setPbpPick = useCallback((name) => {
    setPbpPickState(name);
    writePref(`st.voice.pbp.${lang}`, name);
  }, [lang]);
  const setColorPick = useCallback((name) => {
    setColorPickState(name);
    writePref(`st.voice.color.${lang}`, name);
  }, [lang]);
  const currentVoiceRef = useRef(null);

  const ranked = useMemo(() => rankVoices(voices, lang), [voices, lang]);
  const pbpVoice = ranked.find((v) => v.name === pbpPick) || ranked[0] || null;
  const colorVoice =
    colorPick === "__same__" ? null :
    ranked.find((v) => v.name === colorPick && v.name !== pbpVoice?.name) ||
    ranked.find((v) => v !== pbpVoice && v.name !== pbpVoice?.name) ||
    null;
  cfgRef.current = { enabled, volume, lang, pbpVoice, colorVoice, voices, rateMul, neural };

  useEffect(() => {
    if (!synth) return undefined;
    const update = () => {
      try {
        setVoices(synth.getVoices() || []);
      } catch {
        /* ignore */
      }
    };
    update();
    if (synth.addEventListener) synth.addEventListener("voiceschanged", update);
    else synth.onvoiceschanged = update;
    return () => {
      if (synth.removeEventListener) synth.removeEventListener("voiceschanged", update);
      else synth.onvoiceschanged = null;
    };
  }, [synth]);

  const haltOutput = useCallback(() => {
    tokenRef.current += 1;
    clearTimeout(killRef.current);
    clearTimeout(capRef.current);
    Object.values(seatsRef.current).forEach((a) => {
      try {
        trailOff(a);
      } catch {
        /* ignore */
      }
    });
    try {
      synth?.cancel();
    } catch {
      /* ignore */
    }
    audioRef.current = null;
    busyRef.current = false;
  }, [synth]);

  const nowRef = useRef(null);
  const playNextRef = useRef(() => {});
  playNextRef.current = () => {
    const q = queueRef.current;
    const now = Date.now();
    // Lateness is judged against the game, not the wall clock, and a call that is no longer true is dropped.
    while (q.length && (now - num(q[0]._at, now) > (LONG_LINE.has(q[0].kind) ? 45000 : STALE_MS) || (!q[0]._set && keepRef?.current && !keepRef.current(q[0])))) q.shift();
    const line = q.shift();
    const cfg = cfgRef.current;
    if (!line || !cfg.enabled) {
      busyRef.current = false;
      setCurrent(null);
      return;
    }
    const token = ++tokenRef.current;
    const done = () => {
      if (tokenRef.current !== token) return;
      clearTimeout(killRef.current);
      busyRef.current = false;
      setCurrent(null);
      playNextRef.current();
    };
    busyRef.current = true;
    nowRef.current = line;
    setCurrent(line);
    const hint = line.tts_hint || {};
    const pauseMs = clampN(num(hint.pause_before_ms, 0), 0, 400);
    // Neural clip (prefetched when the line arrived, ahead of reveal). One Audio element per seat, so
    // play-by-play and analyst cut each other off like a real booth.
    const wantsClip = !!(line.audio_url || line.audio_key);
    const rec = wantsClip ? clipsRef?.current?.get(line.id) : null;
    if (rec && rec.url) {
      const seat = line.speaker === "color" ? "color" : line.speaker === "pa" ? "pa" : "pbp";
      try {
        Object.values(seatsRef.current).forEach((x) => trailOff(x));
      } catch {
        /* ignore */
      }
      const a = new Audio();                   // a fresh one, so the line before it can trail off underneath
      a.preload = "auto";
      seatsRef.current[seat] = a;
      a.onended = done;
      a.onerror = done;
      a.src = rec.url;
      const energy = clampN(num(hint.energy, line.profile === "hype" ? 0.9 : 0.55), 0, 1);
      a.volume = clampN(num(cfg.volume, 1) * (0.92 + 0.08 * energy), 0, 1);
      audioRef.current = a;
      setLastPath("neural");
      const start = () => {
        if (tokenRef.current !== token) return;
        a.play().catch(done);
      };
      if (pauseMs) killRef.current = setTimeout(start, pauseMs);
      else start();
      capRef.current = setTimeout(() => {
        if (tokenRef.current === token) done();
      }, 30000);
      return;
    }
    if (wantsClip && (!rec || rec.state === "loading") && Date.now() - num(line._at, 0) < CLIP_WAIT_MS * (line._set ? 2.5 : 1)) {
      // Not ready yet: wait a moment, then try again.
      killRef.current = setTimeout(() => {
        if (tokenRef.current !== token) return;
        tokenRef.current += 1;
        queueRef.current.unshift(line);
        busyRef.current = false;
        playNextRef.current();
      }, 120);
      return;
    }
    if (!BROWSER_VOICE || (cfg.neural && cfg.lang === "en")) {      // one booth, two voices: a robot never fills in for them
      // Captions only: hold each line just long enough to read, so the call keeps up with the play.
      const hold = line.kind === "story" ? 1100 + String(line.text || "").length * 34 : 650 + String(line.text || "").length * 24;
      killRef.current = setTimeout(done, Math.min(line.kind === "story" ? 4200 : 2400, hold));
      return;
    }
    setLastPath("browser");
    const isColor = line.speaker === "color";
    const lineVoices = line.lang && line.lang !== cfg.lang ? rankVoices(cfg.voices, line.lang) : null;
    const pbp = lineVoices ? lineVoices[0] : cfg.pbpVoice;
    const col = lineVoices ? lineVoices[1] || null : cfg.colorVoice;
    const isPa = line.speaker === "pa";                  // the building's own voice: slow, deep, a third person if there is one
    const paVoice = isPa ? cfg.voices.find((v) => /guy|davis|david|mark|george|ryan|brian|daniel/i.test(v.name) && String(v.lang).slice(0, 2) === String(cfg.lang).slice(0, 2) && v !== pbp && v !== col) : null;
    const voice = isPa ? paVoice || pbp : isColor ? col || pbp : pbp;
    if (!synth || !voice) {
      // No voice for this language: captions only, held long enough to read.
      killRef.current = setTimeout(done, Math.min(5000, 1200 + String(line.text || "").length * 45));
      return;
    }
    const fullText = String(line.tts_text || line.text || "");
    const chunks = prosodyChunks(fullText, {
      profile: line.profile,
      speaker: line.speaker,
      lang: line.lang || cfg.lang,
      rateMul: num(cfg.rateMul, 1),
      // Same voice for both seats? Shift the colour analyst's pitch so they still sound like two people.
      sameVoice: isColor && !col,
      seed: line.id,
    });
    if (!chunks.length) {
      done();
      return;
    }
    const vol = Math.max(0, Math.min(1, num(cfg.volume, 0.8)));
    currentVoiceRef.current = voice;
    const utterances = chunks.map((c, i) => {
      const u = new SpeechSynthesisUtterance(c.text);
      u.voice = voice;
      u.lang = voice.lang;
      u.rate = isPa ? 0.84 : c.rate;
      u.pitch = isPa ? (paVoice ? 0.8 : 0.55) : c.pitch;
      u.volume = vol * c.volume;
      u.onerror = done;
      if (i === chunks.length - 1) u.onend = done;
      return u;
    });
    killRef.current = setTimeout(() => {
      if (tokenRef.current !== token) return;
      setStalls((n) => n + 1);
      try {
        synth.cancel();
      } catch {
        /* ignore */
      }
      done();
    }, Math.max(UTTER_TIMEOUT_MS, 3000 + (fullText.length * 95) / num(cfg.rateMul, 1)));
    const speakAll = () => {
      if (tokenRef.current !== token) return;
      try {
        utterances.forEach((u) => synth.speak(u));
      } catch {
        done();
      }
    };
    if (pauseMs) setTimeout(speakAll, pauseMs);
    else speakAll();
  };

  // Enqueue newly revealed lines.
  useEffect(() => {
    const seen = seenRef.current;
    const fresh = (lines || []).filter((l) => l && has(l.id) && !seen.has(l.id));
    fresh.forEach((l) => seen.add(l.id));
    if (!enabled || !fresh.length) return;
    const now = Date.now();
    for (const l of fresh) {
      const isStory = LONG_LINE.has(l.kind);
      // Stories are told in sequence (intermissions arrive in one burst), so they get a longer life than play calls.
      if (now - num(l._at, 0) > (isStory ? 45000 : STALE_MS)) continue;
      if (num(l.priority) >= 3) {
        haltOutput();
        queueRef.current = [l];
        playNextRef.current();
        continue;
      }
      const q = queueRef.current;
      const cur = nowRef.current;
      if (num(l.priority) === 2 && l.speaker !== "color" && busyRef.current && cur && num(cur.priority, 1) < 2 && TALE.has(cur.kind) && ((!l.audio_url && !l.audio_key) || clipsRef?.current?.get(l.id)?.url)) {
        haltOutput();                          // the tale trails off: something is happening on the ice
        queueRef.current = [l];
        playNextRef.current();
        continue;
      }
      q.push(l);
      const cap = q.every((x) => x.kind === "story") ? 8 : 3; // a short queue: the booth stays with the play
      while (q.length > cap) {
        let drop = 0;
        for (let i = 1; i < q.length; i += 1) if (num(q[i].priority) < num(q[drop].priority)) drop = i;
        q.splice(drop, 1);
      }
      if (!busyRef.current) playNextRef.current();
    }
  }, [lines, enabled, haltOutput]);

  // Chrome watchdog: keep the engine from going silent mid-game.
  useEffect(() => {
    if (!synth || !enabled) return undefined;
    const id = setInterval(() => {
      try {
        // Only network voices (Google/Online) suffer Chrome's long-utterance stall; nudging local voices makes them stutter.
        if (synth.speaking && !synth.paused && currentVoiceRef.current && currentVoiceRef.current.localService === false) {
          synth.pause();
          synth.resume();
        }
      } catch {
        /* ignore */
      }
    }, WATCHDOG_MS);
    return () => clearInterval(id);
  }, [synth, enabled]);

  useEffect(() => {
    if (!enabled) {
      queueRef.current = [];
      haltOutput();
      setCurrent(null);
    }
  }, [enabled, haltOutput]);

  useEffect(() => () => haltOutput(), [haltOutput]);

  /** Must run inside the "Sound on" click: browsers only allow speech after a user gesture. */
  const prime = useCallback(() => {
    if (!synth) return;
    try {
      synth.cancel();
      setVoices(synth.getVoices() || []);
      const u = new SpeechSynthesisUtterance(".");
      u.volume = 0;
      u.onend = () => setPrimed(true);
      synth.speak(u);
      synth.resume();
      setTimeout(() => setPrimed(true), 600);
    } catch {
      /* ignore */
    }
  }, [synth]);

  /** A written line for a set piece (the opening, a stoppage nobody saw coming). It waits its turn behind the one being spoken. */
  const say = useCallback((line) => {
    if (!enabled || !line) return;
    queueRef.current = [...queueRef.current.filter((l) => l._set).slice(-1), { ...line, _set: true, _at: Date.now() }];
    if (!busyRef.current) playNextRef.current();
  }, [enabled]);
  const hush = useCallback(() => {
    queueRef.current = [];
    haltOutput();
    setCurrent(null);
  }, [haltOutput]);

  let status = "off";
  if (!synth) status = "unsupported";
  else if (!voices.length) status = "loading";
  else if (!pbpVoice) status = "novoice";
  else if (current) status = "speaking";
  else status = "ready";

  return {
    current,
    speaking: !!current,
    status,
    primed,
    stalls,
    pbpName: pbpVoice?.name || "",
    colorName: colorVoice?.name || "",
    choices: ranked.map((v) => ({ name: v.name, natural: NATURAL_RE.test(v.name || ""), lang: v.lang })),
    hasNatural: ranked.some((v) => NATURAL_RE.test(v.name || "")),
    rateMul,
    setRateMul,
    setPbpPick,
    setColorPick,
    supported: !!synth,
    lastPath,
    prime,
    say,
    hush,
  };
}

/* ==========================================================================
   Audio: procedural crowd bed + goal horn (WebAudio, no files)
   ========================================================================== */
const MOOD_BAND = { quiet: 420, buzz: 640, loud: 860, roar: 1150, restless: 560, boo: 300 };

function useCrowdAudio({ enabled, level, mood, duck, goalPulse, hornPulse, volume }) {
  const ctxRef = useRef(null);
  const nodesRef = useRef(null);
  const baseRef = useRef(0.1);

  const unlock = useCallback(() => {
    if (ctxRef.current) {
      ctxRef.current.resume?.();
      return;
    }
    const AC = typeof window !== "undefined" ? window.AudioContext || window.webkitAudioContext : null;
    if (!AC) return;
    const ctx = new AC();
    const len = Math.floor(ctx.sampleRate * 3);
    const buf = ctx.createBuffer(2, len, ctx.sampleRate);
    for (let ch = 0; ch < 2; ch += 1) {
      const d = buf.getChannelData(ch);
      let b0 = 0;
      let b1 = 0;
      let b2 = 0;
      for (let i = 0; i < len; i += 1) {
        const w = Math.random() * 2 - 1;
        b0 = 0.99765 * b0 + w * 0.099046;
        b1 = 0.963 * b1 + w * 0.2965164;
        b2 = 0.57 * b2 + w * 1.0526913;
        d[i] = (b0 + b1 + b2 + w * 0.1848) * 0.2;
      }
    }
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.loop = true;
    const band = ctx.createBiquadFilter();
    band.type = "bandpass";
    band.frequency.value = 640;
    band.Q.value = 0.5;
    const low = ctx.createBiquadFilter();
    low.type = "lowpass";
    low.frequency.value = 2600;
    const crowd = ctx.createGain();
    crowd.gain.value = 0;
    const master = ctx.createGain();
    master.gain.value = 0;
    src.connect(band);
    band.connect(low);
    low.connect(crowd);
    crowd.connect(master);
    master.connect(ctx.destination);
    src.start();
    // the murmur under the roar: a few bands of voices that come and go on their own
    [[310, 0.11, 0.5], [520, 0.17, 0.42], [890, 0.23, 0.26], [1450, 0.31, 0.12]].forEach(([f, rate, amt], i) => {
      const s2 = ctx.createBufferSource();
      s2.buffer = buf;
      s2.loop = true;
      s2.playbackRate.value = 0.8 + i * 0.13;
      const b2 = ctx.createBiquadFilter();
      b2.type = "bandpass";
      b2.frequency.value = f;
      b2.Q.value = 3.2;
      const g2 = ctx.createGain();
      g2.gain.value = amt;
      const lfo = ctx.createOscillator();
      const deep = ctx.createGain();
      lfo.frequency.value = rate;
      deep.gain.value = amt * 0.5;
      lfo.connect(deep);
      deep.connect(g2.gain);
      lfo.start();
      s2.connect(b2);
      b2.connect(g2);
      g2.connect(crowd);
      s2.start(0, i * 0.7);
    });
    ctxRef.current = ctx;
    nodesRef.current = { band, low, crowd, master };
  }, []);

  // master volume / mute
  useEffect(() => {
    const ctx = ctxRef.current;
    const n = nodesRef.current;
    if (!ctx || !n) return;
    n.master.gain.setTargetAtTime(enabled ? Math.max(0, Math.min(1, volume)) * 0.9 : 0, ctx.currentTime, 0.15);
  }, [enabled, volume]);

  // crowd bed follows level / mood, ducked while the commentator speaks
  useEffect(() => {
    const ctx = ctxRef.current;
    const n = nodesRef.current;
    if (!ctx || !n) return;
    const lvl = Math.max(0, Math.min(1, num(level, 0.3)));
    const base = (0.2 + lvl * 0.42) * (duck ? 0.3 : 1); // the building drops well under the announcers
    baseRef.current = base;
    n.crowd.gain.setTargetAtTime(base, ctx.currentTime, duck ? 0.12 : 0.45);
    n.band.frequency.setTargetAtTime(MOOD_BAND[mood] || 640, ctx.currentTime, 0.6);
    n.band.Q.setTargetAtTime(mood === "boo" ? 1.6 : 0.5, ctx.currentTime, 0.6);
  }, [level, mood, duck, enabled]);

  // boo: low moaning voices + short whistles
  const prevMood = useRef(mood);
  useEffect(() => {
    const was = prevMood.current;
    prevMood.current = mood;
    const ctx = ctxRef.current;
    const n = nodesRef.current;
    if (!ctx || !n || !enabled || mood !== "boo" || was === "boo") return;
    const t = ctx.currentTime;
    const lp = ctx.createBiquadFilter();
    lp.type = "lowpass";
    lp.frequency.value = 520;
    const g = ctx.createGain();
    g.gain.setValueAtTime(0, t);
    g.gain.linearRampToValueAtTime(0.16, t + 0.4);
    g.gain.linearRampToValueAtTime(0.12, t + 1.6);
    g.gain.linearRampToValueAtTime(0, t + 2.4);
    lp.connect(g);
    g.connect(n.master);
    [118, 131, 147, 163].forEach((f, i) => {
      const o = ctx.createOscillator();
      o.type = "triangle";
      o.frequency.setValueAtTime(f, t);
      o.frequency.linearRampToValueAtTime(f * 0.86, t + 2.3);
      o.detune.value = (i - 1.5) * 9;
      o.connect(lp);
      o.start(t);
      o.stop(t + 2.5);
    });
    [0.3, 1.1].forEach((off) => {
      const o = ctx.createOscillator();
      const wg = ctx.createGain();
      o.type = "sine";
      o.frequency.setValueAtTime(2700, t + off);
      o.frequency.linearRampToValueAtTime(2300, t + off + 0.45);
      wg.gain.setValueAtTime(0, t + off);
      wg.gain.linearRampToValueAtTime(0.035, t + off + 0.05);
      wg.gain.linearRampToValueAtTime(0, t + off + 0.5);
      o.connect(wg);
      wg.connect(n.master);
      o.start(t + off);
      o.stop(t + off + 0.55);
    });
  }, [mood, enabled]);

  // goal swell
  const prevGoal = useRef(goalPulse);
  useEffect(() => {
    if (prevGoal.current === goalPulse) return;
    prevGoal.current = goalPulse;
    const ctx = ctxRef.current;
    const n = nodesRef.current;
    if (!ctx || !n || !enabled) return;
    const t = ctx.currentTime;
    n.crowd.gain.cancelScheduledValues(t);
    n.crowd.gain.setValueAtTime(n.crowd.gain.value, t);
    n.crowd.gain.linearRampToValueAtTime(0.78, t + 0.35);
    n.crowd.gain.setTargetAtTime(baseRef.current, t + 1.4, 1.6);
    n.band.frequency.cancelScheduledValues(t);
    n.band.frequency.setValueAtTime(n.band.frequency.value, t);
    n.band.frequency.linearRampToValueAtTime(1500, t + 0.3);
    n.band.frequency.setTargetAtTime(MOOD_BAND[mood] || 640, t + 1.5, 1.4);
  }, [goalPulse, enabled, mood]);

  // home goal horn
  const prevHorn = useRef(hornPulse);
  useEffect(() => {
    if (prevHorn.current === hornPulse) return;
    prevHorn.current = hornPulse;
    const ctx = ctxRef.current;
    const n = nodesRef.current;
    if (!ctx || !n || !enabled) return;
    const t = ctx.currentTime + 0.05;
    const shaper = ctx.createWaveShaper();
    const curve = new Float32Array(256);
    for (let i = 0; i < 256; i += 1) {
      const x = (i / 255) * 2 - 1;
      curve[i] = Math.tanh(x * 2.4);
    }
    shaper.curve = curve;
    const lp = ctx.createBiquadFilter();
    lp.type = "lowpass";
    lp.frequency.value = 1300;
    const g = ctx.createGain();
    g.gain.setValueAtTime(0, t);
    g.gain.linearRampToValueAtTime(0.2, t + 0.07);
    g.gain.setValueAtTime(0.2, t + 2.5);
    g.gain.linearRampToValueAtTime(0, t + 3.2);
    shaper.connect(lp);
    lp.connect(g);
    g.connect(n.master);
    [69, 138, 174, 207].forEach((f) => {
      const o = ctx.createOscillator();
      o.type = "sawtooth";
      o.frequency.setValueAtTime(f * 0.97, t);
      o.frequency.linearRampToValueAtTime(f, t + 0.12);
      o.connect(shaper);
      o.start(t);
      o.stop(t + 3.3);
    });
  }, [hornPulse, enabled]);

  useEffect(
    () => () => {
      try {
        ctxRef.current?.close();
      } catch {
        /* ignore */
      }
      ctxRef.current = null;
      nodesRef.current = null;
    },
    []
  );

  /** The warm-up tape: on while it is wanted and the sound is on. */
  const tape = useRef(null);
  const [wantTape, setWantTape] = useState(false);
  useEffect(() => {
    const ctx = ctxRef.current;
    const n = nodesRef.current;
    if (!wantTape || !enabled || !ctx || !n) return undefined;
    const gain = ctx.createGain();
    gain.connect(n.master);
    const stop = hypeMusic(ctx, gain, { loud: 0.52 });
    tape.current = { gain, ctx };
    return () => {
      tape.current = null;
      stop(1.4);
    };
  }, [wantTape, enabled]);
  useEffect(() => {
    const m = tape.current;
    if (m) m.gain.gain.setTargetAtTime(duck ? 0.42 : 1, m.ctx.currentTime, 0.18); // under the voices, never over them
  }, [duck, wantTape, enabled]);

  /** Procedural SFX: pass, shot, boards, whistle, organ stings, final horn. No files. */
  const sfx = useCallback(
    (kind) => {
      const ctx = ctxRef.current;
      const n = nodesRef.current;
      if (!ctx || !n || !enabled) return;
      const t = ctx.currentTime + 0.01;
      const out = ctx.createGain();
      out.connect(n.master);
      const noise = (dur, type, freq, q, peak) => {
        const len = Math.max(1, Math.floor(ctx.sampleRate * dur));
        const b = ctx.createBuffer(1, len, ctx.sampleRate);
        const d = b.getChannelData(0);
        for (let i = 0; i < len; i += 1) d[i] = (Math.random() * 2 - 1) * Math.pow(1 - i / len, 3);
        const src = ctx.createBufferSource();
        src.buffer = b;
        const f = ctx.createBiquadFilter();
        f.type = type;
        f.frequency.value = freq;
        f.Q.value = q;
        const g = ctx.createGain();
        g.gain.value = peak;
        src.connect(f);
        f.connect(g);
        g.connect(out);
        src.start(t);
      };
      const tone = (type, f0, f1, start, dur, peak) => {
        const o = ctx.createOscillator();
        const g = ctx.createGain();
        o.type = type;
        o.frequency.setValueAtTime(f0, t + start);
        if (f1 !== f0) o.frequency.exponentialRampToValueAtTime(Math.max(20, f1), t + start + dur);
        g.gain.setValueAtTime(0, t + start);
        g.gain.linearRampToValueAtTime(peak, t + start + 0.012);
        g.gain.exponentialRampToValueAtTime(0.0008, t + start + dur);
        o.connect(g);
        g.connect(out);
        o.start(t + start);
        o.stop(t + start + dur + 0.05);
        return o;
      };
      // Eighteen thousand people making the same noise: many voices through a mouth-shaped filter, on a swell of air.
      const crowdCall = (from, to, dur, mouth, peak) => {
        const g = ctx.createGain();
        g.gain.setValueAtTime(0.0001, t);
        g.gain.linearRampToValueAtTime(peak, t + dur * 0.22);
        g.gain.linearRampToValueAtTime(peak * 0.7, t + dur * 0.55);
        g.gain.linearRampToValueAtTime(0.0001, t + dur);
        g.connect(out);
        mouth.forEach(([f, q, amt]) => {
          const b = ctx.createBiquadFilter();
          b.type = "bandpass";
          b.frequency.value = f;
          b.Q.value = q;
          const a = ctx.createGain();
          a.gain.value = amt;
          b.connect(a);
          a.connect(g);
          for (let i = 0; i < 6; i += 1) {
            const o = ctx.createOscillator();
            const v = (i % 2 ? 1.5 : 1) * (0.93 + Math.random() * 0.14);
            const late = Math.random() * 0.12;
            o.type = "sawtooth";
            o.frequency.setValueAtTime(from * v, t + late);
            o.frequency.linearRampToValueAtTime(to * v, t + dur);
            const og = ctx.createGain();
            og.gain.value = 0.16;
            o.connect(og);
            og.connect(b);
            o.start(t + late);
            o.stop(t + dur + 0.05);
          }
        });
        n.crowd.gain.cancelScheduledValues(t);
        n.crowd.gain.setTargetAtTime(Math.min(0.85, baseRef.current + peak * 0.9), t, 0.12);
        n.crowd.gain.setTargetAtTime(baseRef.current, t + dur * 0.6, 0.7);
      };
      if (kind === "ooh") crowdCall(230, 165, 1.3, [[430, 5, 1], [820, 6, 0.6]], 0.42);
      else if (kind === "groan") crowdCall(190, 120, 1.5, [[560, 4, 1], [950, 5, 0.5]], 0.34);
      else if (kind === "yell") {
        // a few men on the bench at once: short, sharp, angry
        crowdCall(330, 210, 0.42, [[720, 7, 1], [1500, 6, 0.8]], 0.4);
        crowdCall(290, 165, 1.1, [[640, 7, 1], [1250, 6, 0.8]], 0.34);
      } else if (kind === "relief") crowdCall(170, 150, 0.9, [[500, 3, 0.8], [1100, 4, 0.4]], 0.18);
      else if (kind === "cheer") crowdCall(260, 300, 1.6, [[730, 3, 1], [1250, 3, 0.8], [2500, 3, 0.3]], 0.4);
      else if (kind === "swell") crowdCall(200, 250, 2.6, [[600, 2, 0.6], [1200, 2.5, 0.5]], 0.24);
      else if (kind === "pass") {
        noise(0.05, "bandpass", 2400, 3, 0.18);
        tone("sine", 980, 700, 0, 0.06, 0.05);
      } else if (kind === "shot") {
        noise(0.09, "highpass", 1800, 0.8, 0.42);
        tone("sine", 160, 60, 0, 0.12, 0.2);
      } else if (kind === "boards") {
        tone("sine", 95, 50, 0, 0.28, 0.32);
        noise(0.18, "lowpass", 420, 0.7, 0.3);
      } else if (kind === "pad") {
        noise(0.12, "lowpass", 700, 0.8, 0.45);
        tone("sine", 140, 70, 0, 0.12, 0.16);
      } else if (kind === "post") {
        tone("triangle", 1750, 1690, 0, 0.7, 0.16);
        tone("sine", 2630, 2600, 0, 0.45, 0.08);
      } else if (kind === "hit" || kind === "bighit") {
        noise(0.2, "lowpass", 300, 0.7, kind === "hit" ? 0.35 : 0.6);
        tone("sine", 80, 42, 0, 0.3, kind === "hit" ? 0.22 : 0.4);
        if (kind === "bighit") noise(0.35, "bandpass", 1500, 1.5, 0.16); // the glass
      } else if (kind === "tick") {
        noise(0.03, "bandpass", 1900, 4, 0.12);
      } else if (kind === "skate") {
        noise(0.16, "highpass", 3200, 0.6, 0.06);
      } else if (kind === "whistle") {
        // a pea whistle: two close, loud tones with a fast flutter, and a breath of air
        [2650, 3120].forEach((f, i) => {
          const o = tone("square", f, f * 0.985, 0, 0.62, i ? 0.05 : 0.075);
          const lfo = ctx.createOscillator();
          const lg = ctx.createGain();
          lfo.frequency.value = 34;
          lg.gain.value = 120;
          lfo.connect(lg);
          lg.connect(o.frequency);
          lfo.start(t);
          lfo.stop(t + 0.65);
        });
        noise(0.5, "highpass", 4200, 0.7, 0.05);
      } else if (kind === "organ" || kind === "charge") {
        // Rink organ: square + sine stack per note. "charge" = the classic rising call.
        const notes = kind === "charge" ? [392, 523.25, 659.25, 783.99, 659.25, 783.99] : [523.25, 659.25, 783.99, 1046.5];
        const step = kind === "charge" ? 0.16 : 0.12;
        notes.forEach((f, i) => {
          const dur = kind === "charge" && i >= 4 ? 0.45 : step * 0.95;
          tone("square", f, f, i * step, dur, 0.035);
          tone("sine", f / 2, f / 2, i * step, dur, 0.05);
        });
      } else if (kind === "alert") {
        // coaching decision chime (priority 3)
        tone("sine", 880, 880, 0, 0.18, 0.09);
        tone("sine", 1318.5, 1318.5, 0.14, 0.3, 0.08);
      } else if (kind === "horn") {
        [69, 138, 174].forEach((f) => tone("sawtooth", f, f, 0, 2.2, 0.06));
      }
    },
    [enabled]
  );

  // The club's own goal song, once the horn dies down. It stops for the next faceoff.
  const songRef = useRef(null);
  const song = useCallback(
    (team) => {
      const ctx = ctxRef.current;
      const n = nodesRef.current;
      songRef.current?.();
      songRef.current = null;
      if (team && ctx && n && enabled) songRef.current = playGoalSong(ctx, n.master, team);
    },
    [enabled]
  );
  // The building sings, and the visitors' fans sing back.
  const singRef = useRef(null);
  const clipsOf = useRef(new Map());
  const sing = useCallback(
    (text, opts) => {
      const ctx = ctxRef.current;
      const n = nodesRef.current;
      singRef.current?.();
      singRef.current = null;
      if (!text || !ctx || !n || !enabled) return;
      if (!opts?.key) {
        singRef.current = singChant(ctx, n.master, text, opts);
        return;
      }
      // The words are really shouted (made once by the voice program). It may still be busy: give it a moment, then sing it here.
      let dead = false;
      let stop = null;
      singRef.current = () => {
        dead = true;
        stop?.();
      };
      (async () => {
        const store = clipsOf.current;
        let clip = store.get(opts.key);
        for (let i = 0; !clip && i < 18 && !dead; i += 1) {
          try {
            const r = await fetch(`${liveTtsUrl(opts.key)}?need=0`);
            if (r.status === 200) clip = await ctx.decodeAudioData(await r.arrayBuffer());
            else if (r.status !== 202) break;
          } catch {
            break;
          }
          if (!clip) await new Promise((ok) => setTimeout(ok, 450));
        }
        if (dead) return;
        if (!clip) {
          stop = singChant(ctx, n.master, text, opts);
          return;
        }
        store.set(opts.key, clip);
        const s = ctx.createBufferSource();
        const g = ctx.createGain();
        s.buffer = clip;
        g.gain.value = Math.min(1.6, num(opts.loud, 0.4) * 2.4);
        s.connect(g);
        if (ctx.createStereoPanner && opts.side === "away") {
          const pan = ctx.createStereoPanner();
          pan.pan.value = 0.55;
          g.connect(pan);
          pan.connect(n.master);
        } else g.connect(n.master);
        s.start();
        const t1 = ctx.currentTime;
        g.gain.setTargetAtTime(0, t1 + Math.max(1, clip.duration - 0.7), 0.25);
        stop = () => {
          g.gain.cancelScheduledValues(ctx.currentTime);
          g.gain.setTargetAtTime(0, ctx.currentTime, 0.3);
          setTimeout(() => { try { s.stop(); } catch { /* already over */ } }, 1300);
        };
      })();
    },
    [enabled]
  );
  return { tape: setWantTape, unlock, sfx, song, sing };
}


/* ==========================================================================
   Small pieces
   ========================================================================== */
const Est = ({ title = "Estimated by the sim, not measured" }) => (
  <sup className="lg-est" title={title}>
    est.
  </sup>
);

/** One fatigue bar everywhere: green -> amber -> red, always labelled as an estimate. */
function Fatigue({ value }) {
  if (!has(value)) return <span className="lg-fat is-none" title="No fatigue data" />;
  const f = Math.max(0, Math.min(1, num(value)));
  const lvl = f > 0.72 ? "is-red" : f > 0.45 ? "is-amber" : "is-green";
  return (
    <span className={`lg-fat ${lvl}`} title={`Fatigue ${Math.round(f * 100)}% (estimated)`}>
      <i style={{ width: `${Math.max(6, Math.round(f * 100))}%` }} />
    </span>
  );
}

/** A team chip in its identity (home dark kit / away white with trim). */
const TeamChip = ({ side, colors, teams, children, className = "" }) => (
  <span className={`lg-chip is-${side} ${className}`} style={colors[side]?.chip}>
    {children || teams?.[side]?.abbr || (side === "home" ? "HME" : "AWY")}
  </span>
);

/** The TV scoreboard, cut like a network graphic: two slanted club panels, the clock, and one line of context underneath. */
function Scorebug({ teams, colors, score, sog, period, clockText, manpower, flashSide, final, intermission, late, stopped, context, momentum }) {
  const mp = manpower || {};
  const state = upper(mp.state) || "EV";
  const abbr = (side) => teams?.[side]?.abbr || (side === "home" ? "HOME" : "AWAY");
  const ppSide = mp.pp_side;
  const showPP = !final && ppSide && (state === "PP" || state === "SH");
  const en = !final && state === "EN";
  const even = !final && /^[345]V[345]$/.test(state) && state !== "5V5" && clockText !== "SO" ? `${state[0]} on ${state[2]}` : null;
  const block = (side) => {
    const card = teams?.[side] || {};
    const n = num(score?.[side]);
    const lit = flashSide === side;
    return (
      <div className={`lg-nb__team is-${side}${lit ? " is-goal" : ""}${showPP && ppSide === side ? " is-up" : ""}`} style={{ "--st-bg": colors[side].id, "--st-fg": colors[side].idInk }} title={`${card.name || ""}${card.is_user ? " (your club)" : ""}`}>
        <TeamMark team={card} size={96} className="lg-nb__mark" />
        <b className="lg-nb__abbr">{lit ? "GOAL" : abbr(side)}</b>
        <strong className="lg-nb__score" key={`${side}-${n}`}>
          {n}
        </strong>
      </div>
    );
  };
  const periodLabel = final ? `Final${final.decision && final.decision !== "REG" ? ` / ${final.decision}` : ""}` : intermission ? "Int." : periodName(period);
  const pull = Math.max(-1, Math.min(1, num(momentum?.value)));
  const tab = showPP ? (
    <div className="lg-nb__tab" key="pp" title={`${teams?.[ppSide]?.name || ""} power play`}>
      <b>{abbr(ppSide)}</b> {/^PP$/i.test(mp.text || "PP") ? "Power play" : mp.text}
      {has(mp.pp_sec_left) ? <em>{mmss(mp.pp_sec_left)}</em> : null}
      {has(mp.pp_sec_left) ? <i style={{ width: `${Math.max(0, Math.min(100, (num(mp.pp_sec_left) / Math.max(120, num(mp.pp_len, 120))) * 100))}%` }} /> : null}
    </div>
  ) : en ? (
    <div className="lg-nb__tab is-en" key="en" title="The goalie is on the bench for an extra attacker">
      {mp.en_side ? `${abbr(mp.en_side)} net empty` : "Empty net"}
    </div>
  ) : even ? (
    <div className="lg-nb__tab is-even" key="even">{even}</div>
  ) : null;
  return (
    <div className={`lg-nb${late ? " is-late" : ""}${stopped ? " is-stopped" : ""}`} role="group" aria-label="Scoreboard">
      <div className="lg-nb__strip">
        {block("away")}
        {block("home")}
        <div className="lg-nb__clock">
          <span>{periodLabel}</span>
          {!final ? <b>{clockText}</b> : null}
        </div>
      </div>
      {!final && momentum ? (
        <i className="lg-nb__mom" title={`Momentum: ${momentum.label || (Math.abs(pull) > 0.2 ? abbr(pull > 0 ? "home" : "away") : "even")}`} style={{ background: `linear-gradient(90deg, ${colors.away.id} calc(${50 - 45 * pull}% - 2px), #fff 0, #fff calc(${50 - 45 * pull}% + 2px), ${colors.home.id} 0)` }} />
      ) : null}
      <div className="lg-nb__lower">
        {tab}
        {has(sog?.home) || has(sog?.away) ? (
          <span className="lg-nb__shots">
            Shots <b>{num(sog?.away)}</b>
            <b>{num(sog?.home)}</b>
          </span>
        ) : null}
        <span className="lg-nb__line">
          <b>{context.top}</b> {context.line}
        </span>
      </div>
    </div>
  );
}

const lastShot = (e) => ({ side: e.side, who: surnameOf(e.shooter_name) || "", end: SHOT_ENDS[e.type === "goal" ? "GOAL" : upper(e.outcome)] || "", xg: num(e.xg) });
const SHOT_ENDS = { SAVED: "saved", GOAL: "goal", BLOCKED: "blocked", MISSED: "missed", MISS: "missed", WIDE: "missed", POST: "hit the post" };

/** Who is winning the chances: your share of the goals and of the expected goals, and what the last shot was worth. */
function ChanceBox({ side, teams, score, xg, last }) {
  const us = side === "away" ? "away" : "home";
  const them = otherSide(us);
  const pct = (a, b) => (num(a) + num(b) > 0 ? `${Math.round((100 * num(a)) / (num(a) + num(b)))}%` : "–");
  const abbr = (s) => teams?.[s]?.abbr || (s === "home" ? "HOME" : "AWAY");
  const cell = (label, value, tip) => (
    <div title={tip}>
      <dt>{label}</dt>
      <dd>{value}</dd>
    </div>
  );
  return (
    <section className="lg-xg" aria-label={`${abbr(us)} goal share and expected goals`}>
      <b className="lg-xg__who">{abbr(us)}</b>
      <dl>
        {cell("Goal share", pct(score?.[us], score?.[them]), "Your part of all the goals in this game")}
        {cell("xG share", pct(xg?.[us], xg?.[them]), "Your part of all the expected goals. Above 50% you have the better chances")}
        {cell("xG for", num(xg?.[us]).toFixed(2), "Goals your shots would bring on an average night")}
        {cell("xG against", num(xg?.[them]).toFixed(2), "Goals their shots would bring on an average night")}
      </dl>
      <p>
        {last ? (
          <>
            <span>Last shot</span> {abbr(last.side)} {last.who}
            {last.end ? `, ${last.end}` : ""} {num(last.xg) >= 0.005 ? <b>{num(last.xg).toFixed(2)} xG</b> : null}
          </>
        ) : (
          <span>No shots yet</span>
        )}
      </p>
    </section>
  );
}

/** The one place on the picture where a short message shows: the strongest one, one at a time. */
function Ribbon({ tag }) {
  return (
    <div className="lg-ribbon" aria-live="polite">
      {tag ? (
        <span key={tag.key} className={`lg-flag is-${tag.kind}`} style={tag.style}>
          {tag.text}
          {tag.sub ? <small>{tag.sub}</small> : null}
        </span>
      ) : null}
    </div>
  );
}

/** Momentum (D24): tug-of-war rope in both team identities, with a label. */
function Momentum({ momentum, colors, teams }) {
  if (!momentum) return <div className="lg-mom is-empty" />;
  const v = Math.max(-1, Math.min(1, num(momentum.value)));
  return (
    <div
      className="lg-mom"
      style={{ "--st-home": colors.home.kit, "--st-away-line": colors.away.trim, "--st-knot": `${50 + v * 45}%` }}
      title="Momentum: shots, chances, hits, battles won and time in the zone, lately"
    >
      <TeamChip side="away" colors={colors} teams={teams} />
      <span className="lg-mom__rope">
        <i className="lg-mom__knot" />
      </span>
      <TeamChip side="home" colors={colors} teams={teams} />
      <span className="lg-mom__label">{(Math.abs(v) < 0.15 ? "Even" : v > 0 ? `${teams?.home?.abbr || "Home"} pushing` : `${teams?.away?.abbr || "Away"} pushing`)}</span>
    </div>
  );
}

/* ---------- Rink ---------- */
const SHOT_TYPES = new Set(["slap", "one_timer", "onetimer", "snap", "wrist", "backhand", "tip", "wraparound", "deke"]);
const TRICK_LABEL = { lacrosse: "Lacrosse move", between_legs: "Between the legs", behind_back: "Behind the back", spin: "Spin-o-rama", toe_drag: "Toe drag", no_look: "No-look pass", drop: "Drop pass", give_go: "Give-and-go", bank: "Off the boards to himself", slip: "Through the skates", fake_one_timer: "Fake one-timer" };

/** Lower-third under the rink (D14): never covers the play. */
function Caption({ line, live, talking, off, onVoice }) {
  if (!line) return <div className="lg-caption is-empty" aria-hidden="true" />;
  const color = line.speaker === "color";
  return (
    <div key={line.id} className={`lg-caption is-${line.profile || "calm"} is-${color ? "color" : "pbp"}${live ? " is-live" : " is-old"}`} aria-live="polite">
      <span>
        {line.speaker === "pa" ? "Arena" : color ? "Co-host" : "Play-by-play"}
        {off ? null : (
          <i className={`lg-eq${talking ? " is-on" : ""}`} aria-hidden="true">
            <b />
            <b />
            <b />
          </i>
        )}
      </span>
      <p>{line.text}</p>
      {off ? (
        <button type="button" className="lg-btn lg-hear" onClick={onVoice}>
          Hear the announcers
        </button>
      ) : null}
    </div>
  );
}

/** Scorer card (E6), shown beside the replay. Season totals only when the sim sends them. */
function ScorerCard({ card, colors, teams }) {
  if (!card) return null;
  return (
    <div key={card.seq} className={`lg-scorer is-${card.side}`} style={colors[card.side]?.card}>
      <PlayerHeadshot model player={card.player} size="md" className="lg-scorer__face" teamColors={{ primary: colors[card.side]?.primary, secondary: colors[card.side]?.secondary }} showFlag={false} />
      <div className="lg-scorer__txt">
        <small>{teams?.[card.side]?.abbr} goal</small>
        <b>
          {has(card.number) ? `#${card.number} ` : ""}
          {card.name}
        </b>
        {card.season ? <em>{card.season}</em> : null}
        <span>{card.assists?.length ? `Assists: ${card.assists.join(", ")}` : "Unassisted"}</span>
      </div>
    </div>
  );
}

/** Who has the puck, with his face. */
function PuckCard({ id, loose, roster, colors, teams }) {
  const r = id ? roster.get(id) : null;
  if (!r) return <div className="lg-puck is-empty" aria-hidden="true" />;
  return (
    <div className="lg-puck" style={colors[r.side]?.card}>
      <PlayerHeadshot model key={id} player={facePlayer(id, null, roster, teams)} size="md" className="lg-puck__face" teamColors={{ primary: colors[r.side]?.primary, secondary: colors[r.side]?.secondary }} showFlag={false} />
      <span>
        <small>{loose ? "Last touch" : "On the puck"}</small>
        <b>{surname(roster, id)}</b>
        <em>
          {has(r.number) ? `#${r.number} ` : ""}
          {r.pos || ""}
        </em>
      </span>
    </div>
  );
}

function Seg({ label, opts, value, onPick, disabled, tip }) {
  return (
    <div className="lg-seg" title={tip}>
      <span className="lg-seg__label">{label}</span>
      <div className="lg-seg__opts" role="radiogroup" aria-label={label}>
        {opts.map(([v, text]) => (
          <button key={v} type="button" role="radio" aria-checked={value === v} className={value === v ? "is-on" : ""} disabled={disabled} onClick={() => onPick(v)}>
            {text}
          </button>
        ))}
      </div>
    </div>
  );
}

function StatsTable({ stats, teams, colors, compact }) {
  const a = stats?.away || {};
  const h = stats?.home || {};
  const rows = [];
  const push = (label, key, fmt = (x) => x) => {
    if (!has(a[key]) && !has(h[key])) return;
    rows.push({ label, av: has(a[key]) ? fmt(a[key]) : "–", hv: has(h[key]) ? fmt(h[key]) : "–", an: num(a[key]), hn: num(h[key]) });
  };
  push("Shots on goal", "sog");
  push("Expected goals", "xg", (x) => num(x).toFixed(2));
  push("High-danger chances", "hd_chances");
  if (has(a.pp_opps) || has(h.pp_opps)) {
    rows.push({ label: "Power play", av: `${num(a.pp_goals)}/${num(a.pp_opps)}`, hv: `${num(h.pp_goals)}/${num(h.pp_opps)}`, an: num(a.pp_goals), hn: num(h.pp_goals) });
  }
  push("Attempts blocked", "blocked");
  push("Saves", "saves");
  push("Save %", "sv_pct", fmtPct);
  push("Penalty minutes", "pim");
  if (!rows.length) return <p className="lg-empty">Stats appear once the puck drops.</p>;
  return (
    <div className={`lg-stats${compact ? " is-compact" : ""}`}>
      <div className="lg-stats__head">
        <TeamChip side="away" colors={colors} teams={teams} />
        <span />
        <TeamChip side="home" colors={colors} teams={teams} />
      </div>
      {rows.map((r) => (
        <div key={r.label} className="lg-stats__row">
          <b className={r.an > r.hn ? "is-lead" : ""}>{r.av}</b>
          <span>{r.label}</span>
          <b className={r.hn > r.an ? "is-lead" : ""}>{r.hv}</b>
        </div>
      ))}
    </div>
  );
}

function Plays({ events, teams, colors }) {
  const rows = useMemo(
    () =>
      events
        .filter((e) => e && (e.type === "goal" || e.type === "penalty" || e.type === "period_start" || e.type === "period_end" || e.type === "final" || e.type === "coach" || num(e.importance) >= 2))
        .slice(-60)
        .reverse(),
    [events]
  );
  if (!rows.length) return <p className="lg-empty">Big plays land here, newest on top.</p>;
  return (
    <ol className="lg-plays">
      {rows.map((e) => {
        const col = colors[e.side];
        return (
          <li key={e.seq} className={`lg-play is-${e.type}${num(e.importance) >= 3 ? " is-big" : ""}`}>
            <span className="lg-play__time">
              {e.clock || ""} <small>{periodName(e.period)}</small>
            </span>
            {e.team_abbr || teams?.[e.side]?.abbr ? (
              <span className="lg-play__team" style={col ? { "--st-kit": col.kit, "--st-kit-ink": col.kitInk, "--st-trim": col.trim } : undefined}>
                {e.team_abbr || teams?.[e.side]?.abbr}
              </span>
            ) : (
              <span className="lg-play__team is-none" />
            )}
            <p>
              {e.type === "goal" ? <b className="lg-play__goal">Goal</b> : null}
              {e.description || String(e.type || "").replace("_", " ")}
              {e.type === "goal" && e.score_after ? (
                <small className="lg-play__score">
                  {" "}
                  {teams?.away?.abbr} {e.score_after.away} – {e.score_after.home} {teams?.home?.abbr}
                </small>
              ) : null}
            </p>
          </li>
        );
      })}
    </ol>
  );
}

function GamePanel({ stats, events, teams, colors, names, onNames, watch, onWatch, replaysOn, onReplays, ice3d, onIce3d }) {
  return (
    <div className="lg-gamepanel">
      <section>
        <h3 className="lg-h">Box score</h3>
        <StatsTable stats={stats} teams={teams} colors={colors} />
      </section>
      <section className="lg-gamepanel__plays">
        <h3 className="lg-h">Big plays</h3>
        <Plays events={events} teams={teams} colors={colors} />
      </section>
      <section className="lg-gamepanel__side">
        <h3 className="lg-h">Picture</h3>
        {onNames ? (
          <Seg
            label="Name tags"
            tip="Nothing, numbers plus the puck carrier's name, or every name (V)"
            opts={[
              ["off", "Off"],
              ["key", "Puck carrier"],
              ["all", "Everyone"],
            ]}
            value={names}
            onPick={onNames}
          />
        ) : null}
        <Seg label="What to watch" tip="How much of the game is shown. Players always move at true speed (B)" opts={WATCH_MODES.map(([k, l]) => [k, l])} value={watch} onPick={onWatch} />
        <label className="lg-check" title="A short slow-motion replay after every goal and penalty">
          <input type="checkbox" checked={!!replaysOn} onChange={onReplays} /> Replays
        </label>
        <label className="lg-check" title="The big 3D rink: drag to go all the way round (I)">
          <input type="checkbox" checked={ice3d} onChange={onIce3d} /> 3D view
        </label>
        <MenCheck />
      </section>
    </div>
  );
}

/** 3D players with their own faces, or the pixel ones. */
function MenCheck() {
  const [on, setOn] = useState(() => readPref(MEN_KEY, "3d") !== "pixel");
  const flip = () => { writePref(MEN_KEY, on ? "pixel" : "3d"); setOn(!on); window.dispatchEvent(new Event("nhl-live-men")); };
  return (
    <label className="lg-check" title="Players as 3D models with their own faces. Turn it off for the pixel players">
      <input type="checkbox" checked={on} onChange={flip} /> 3D players
    </label>
  );
}

/* ---------- Help ---------- */
function Help({ teams, onClose }) {
  return (
    <div className="lg-modal" role="dialog" aria-modal="true" aria-label="How this screen works" onClick={onClose}>
      <div className="lg-help" onClick={(e) => e.stopPropagation()}>
        <header className="lg-help__head">
          <h2>How the live game works</h2>
          <button type="button" className="lg-btn is-ghost is-sm" onClick={onClose}>
            Close
          </button>
        </header>
        <div className="lg-help__grid">
          <section>
            <h3 className="lg-h">The screen</h3>
            <p>The rink and the score are the game. The strip above the ice says what just happened. Everything else is behind the buttons at the bottom.</p>
            <h3 className="lg-h">On the ice</h3>
            <ul className="lg-help__legend">
              <li>{teams?.home?.abbr || "Home"} (home) wear their colour. {teams?.away?.abbr || "Away"} (away) wear white.</li>
              <li>
                <i className="lg-help__ring" /> Yellow ring: has the puck
              </li>
              <li>A thin line follows a pass. A thick white and blue streak follows a shot.</li>
              <li>The benches are along the bottom boards. The penalty boxes are behind the top boards.</li>
              <li>Hover a player to see his name. Click him to keep it on. Change name tags with V.</li>
              <li>The camera follows the puck. TV is the fixed broadcast camera. Rink (F) shows the whole sheet. 3D (I) is the big 3D rink: drag to go all the way round it (or Q and E), scroll or pinch to come closer. The small map always shows everyone.</li>
              <li>After every goal a short replay runs in slow motion. Press R or Esc to skip it. You can turn replays off under Plays.</li>
              <li>Want to see a play again? Press R, or pause and choose Watch replay. The game waits while you slow it down, step through it and move the camera.</li>
              <li>The score, scorers, shots and penalties come from the sim. How players move, pass and hit between them is worked out to match, and never changes the result.</li>
            </ul>
            <h3 className="lg-h">How much to watch</h3>
            <ul>
              {WATCH_MODES.map(([k, l, tip]) => (
                <li key={k}>
                  <b>{l}</b>: {tip.replace("True speed. ", "")}.
                </li>
              ))}
            </ul>
            <p>1x is true speed. Slow is for studying a play. 2x and up are fast-forward.</p>
          </section>
          <section>
            <h3 className="lg-h">Coaching</h3>
            <p>Every order (line, tactic, timeout, goalie) starts at the next change and the sim re-plays the rest of the game from there. What you have already watched never changes. The game is worked out a little ahead of the picture, so an order can take half a minute to show.</p>
            <p>An order can be rejected, for example pulling the goalie on a penalty kill, a second timeout, or a line that isn't dressed. The reason shows next to the buttons.</p>
            <ul>
              <li>
                <b>Timeout</b>: one per game. Rests your players and settles momentum.
              </li>
              <li>
                <b>Pull goalie</b>: extra attacker, empty net behind you. Click twice to confirm.
              </li>
              <li>
                <b>Roll lines / Shorten bench</b>: even ice time or lean on your top players.
              </li>
              <li>
                <b>Orders in force</b> show in a strip above the ice, with the time left. Press × to call one off.
              </li>
              <li>
                <b>Shootout</b>: pick your first three shooters in the Game tab.
              </li>
            </ul>
            <h3 className="lg-h">Between periods</h3>
            <p>The booth talks through the period while the ice is cleaned. Press Drive the Zamboni to do it yourself: arrow keys or WASD, or the buttons on a phone.</p>
            <h3 className="lg-h">Fatigue</h3>
            <p>
              Bars go <span className="lg-help__fat is-green">green</span> to <span className="lg-help__fat is-amber">amber</span> to <span className="lg-help__fat is-red">red</span>. They are estimates from time on ice. Tired players lose races and give up chances.
            </p>
          </section>
          <section>
            <h3 className="lg-h">Coaching notes, analytics</h3>
            <p>When a decision is worth making (a line getting caved, their top line out against your fourth, a tired pair, a cold goalie, a swing in momentum) a card pops up at the top right with the numbers behind it and buttons to act. Cards fold into the bell after a while; the bell keeps the full log and can pause the game on critical calls.</p>
            <p>Stats (S) opens the analytics drawer: line and player shot shares (CF%), expected goals, zone starts, ice time, goalies and matchups. Pin it to keep it beside the rink. The strip under the rink shows who is on and how long the shift has run (amber after 45 s, red after 60 s).</p>
            <h3 className="lg-h">Momentum, crowd</h3>
            <p>The bar under the score is momentum: it fills toward the team that is winning battles, holding the zone and creating chances. It gives players a small lift or makes them force plays.</p>
            <p>The home crowd gets loud when its team pushes and goes quiet when it does not. Fans of big-market clubs travel, and you will hear them too. The home bench gets the last change at every whistle.</p>
            <h3 className="lg-h">Sound and language</h3>
            <p>Turn Commentary on once (browsers need a click before they talk). The booth reads the play in your browser's voices.</p>
            <p>
              Missing a voice? On Windows: Settings → Time &amp; language → Speech → Manage voices → Add voices, pick the language, then restart the browser. Edge also offers natural online voices.
            </p>
          </section>
          <section>
            <h3 className="lg-h">Keys</h3>
            <dl className="lg-keys">
              <dt>Space</dt>
              <dd>Pause / resume</dd>
              <dt>1–4</dt>
              <dd>Speed 1x, 2x, 4x, 8x</dd>
              <dt>0</dt>
              <dd>Slow motion</dd>
              <dt>B</dt>
              <dd>Broadcast cut / full game / key moments</dd>
              <dt>F</dt>
              <dd>Full rink / follow the puck</dd>
              <dt>T</dt>
              <dd>Timeout</dd>
              <dt>G</dt>
              <dd>Pull goalie (press twice)</dd>
              <dt>L</dt>
              <dd>Lines drawer</dd>
              <dt>M</dt>
              <dd>Sound on / off</dd>
              <dt>H or ?</dt>
              <dd>This help</dd>
              <dt>R</dt>
              <dd>Instant replay: look at the last play again. Skips a replay that is running</dd>
              <dt>S</dt>
              <dd>Analytics drawer</dd>
              <dt>N</dt>
              <dd>Coaching log</dd>
              <dt>V</dt>
              <dd>Name tags: puck carrier / everyone / off</dd>
              <dt>Esc</dt>
              <dd>Close drawer, help or replay</dd>
            </dl>
          </section>
        </div>
      </div>
    </div>
  );
}

/* ==========================================================================
   v4: on-ice strip, analytics drawer, coaching notifications
   ========================================================================== */
const OZ_KINDS = ["oz_draws", "oz_draw_line", "faceoff_line", "oz_line"];
const PAUSE_CRIT_KEY = "nhl.live.pauseCritical";
const NAMES_KEY = "nhl.live.markerNames";
const NOTIF_KIND_LABEL = {
  fatigue: "Fatigue",
  matchup: "Matchup",
  line_struggling: "Line struggling",
  line_hot: "Line hot",
  goalie: "Goalie",
  pp_unit: "Power play",
  pk_unit: "Penalty kill",
  timeout: "Timeout",
  pull_goalie: "Pull goalie",
  momentum: "Momentum",
  injury: "Injury",
  penalty_trouble: "Penalties",
  opponent_change: "Opponent change",
};
/** 0..1 or 0..100 -> 0..100 */
const pct100 = (v) => (has(v) ? (num(v) <= 1 ? num(v) * 100 : num(v)) : null);
const pctTxt = (v) => (pct100(v) === null ? "–" : `${Math.round(pct100(v))}%`);
const share = (a, b) => (num(a) + num(b) > 0 ? (100 * num(a)) / (num(a) + num(b)) : null);
const fx = (v, d = 1) => (has(v) ? num(v).toFixed(d) : "–");
const signed = (v, d = 0) => (has(v) ? `${num(v) > 0 ? "+" : ""}${num(v).toFixed(d)}` : "–");
const isFDKey = (k) => /^[FD]\d$/.test(String(k || ""));
const surnameOf = (n) => String(n || "").trim().split(" ").slice(-1)[0] || "Shooter";
function surname(roster, pid) {
  const r = roster.get(String(pid)) || {};
  return r.short || (r.name ? String(r.name).split(/\s+/).slice(-1)[0] : `#${pid}`);
}
/** A player object PlayerHeadshot can resolve (id + name + position + team + any headshot fields the sim sends). */
function facePlayer(pid, extra, roster, teams) {
  const r = roster.get(String(pid)) || {};
  const m = { ...r, ...(extra || {}) };
  const side = m.side || r.side;
  return {
    ...m,
    id: pid ?? m.id,
    player_id: pid ?? m.player_id,
    name: m.name || r.name || "",
    position: m.position || m.pos || r.pos || "",
    number: has(m.number) ? m.number : r.number,
    team_id: m.team_id || teams?.[side]?.id || teams?.[side]?.team_id || "",
  };
}
/** Which line keys are on the ice now for a side, from the live on-ice ids. */
function lineKeysOnIce(lines, ids) {
  const set = new Set(ids.map(String));
  let bestF = null;
  let bestD = null;
  let bestS = null;
  for (const l of lines || []) {
    const pids = (l.player_ids || []).map(String);
    if (!pids.length) continue;
    const n = pids.filter((p) => set.has(p)).length;
    const k = String(l.key || "");
    if (/^F/.test(k) && n >= 2 && (!bestF || n > bestF.n)) bestF = { k, n };
    else if (/^D/.test(k) && n >= 1 && (!bestD || n > bestD.n)) bestD = { k, n };
    else if (/^P[PK]/.test(k) && n >= Math.min(4, pids.length) && (!bestS || n > bestS.n)) bestS = { k, n };
  }
  if (bestS) return bestS.k;
  return [bestF?.k, bestD?.k].filter(Boolean).join(" · ");
}

/** Numbers along the top boards (HFM style): who is on, the line keys, and the shift clock. */
function OnIceStrip({ onIce: now, roster, colors, teams, analytics, shiftStart, gameSec, shapes, playOn }) {
  // While a unit changes at a whistle the ice is half empty: keep showing the last full one until the next is out.
  const kept = useRef({ home: [], away: [] });
  const full = (s) => {
    const l = now.filter((p) => p.side === s);
    if (l.filter((p) => upper(roster.get(p.id)?.pos) !== "G").length >= 3 || !kept.current[s].length) kept.current[s] = l;
    return kept.current[s];
  };
  const onIce = [...full("away"), ...full("home")];
  const side = (s) => {
    const ids = onIce.filter((p) => p.side === s).map((p) => p.id);
    const sk = ids.filter((id) => upper(roster.get(id)?.pos) !== "G");
    const order = (id) => ({ C: 0, LW: 1, RW: 2, F: 1, W: 1, D: 3, LD: 3, RD: 4, G: 9 }[upper(roster.get(id)?.pos)] ?? 5);
    ids.sort((a, b) => order(a) - order(b));
    let shift = 0;
    sk.forEach((id) => {
      const st = shiftStart.get(id);
      if (has(st)) shift = Math.max(shift, gameSec - st);
    });
    // power-play and penalty-kill names only while the sides are uneven; six skaters means the goalie is out
    const them = onIce.filter((p) => p.side !== s && upper(roster.get(p.id)?.pos) !== "G").length;
    const uneven = sk.length !== them && sk.length < 6 && them < 6;
    const key = sk.length > 5 ? "6 skaters" : lineKeysOnIce((analytics?.lines?.[s] || []).filter((l) => uneven || !/^P[PK]/.test(String(l.key || ""))), ids);
    const lvl = shift > 60 ? "is-red" : shift > 45 ? "is-amber" : "";
    const special = /^P[PK] /.test(shapes?.[s] || "");
    const shape = uneven && special ? shapes[s] : "";
    return (
      <div className={`lg-onice__team is-${s}`}>
        <TeamChip side={s} colors={colors} teams={teams} />
        <span className="lg-onice__nums">
          {ids.map((id) => {
            const r = roster.get(id) || {};
            const g = upper(r.pos) === "G";
            return (
              <span key={id} className={`lg-onice__n${g ? " is-g" : ""}`} style={colors[s].chip} title={`${r.name || surname(roster, id)}${r.pos ? ` · ${r.pos}` : ""}`}>
                {has(r.number) ? r.number : g ? "G" : "?"}
              </span>
            );
          })}
        </span>
        {shape ? <span className="lg-onice__key is-shape">{shape}</span> : key ? <span className="lg-onice__key">{key}</span> : null}
        {playOn?.side === s ? <span className="lg-onice__style is-play" title="The play they are running">{playOn.name}</span> : !uneven && !special && shapes?.[s] ? <span className="lg-onice__style">{shapes[s]}</span> : null}
        {sk.length ? (
          <span className={`lg-onice__shift ${lvl}`} title="Longest current shift on the ice (estimated)">
            {mmss(shift)}
          </span>
        ) : null}
      </div>
    );
  };
  if (!onIce.length) return null;
  return (
    <div className="lg-onice" aria-label="On the ice now">
      {side("away")}
      {side("home")}
    </div>
  );
}

/* ---------- analytics drawer ---------- */
function SortTh({ k, label, sort, setSort, est, title }) {
  const on = sort.k === k;
  return (
    <th className={on ? "is-sorted" : ""} title={title}>
      <button type="button" onClick={() => setSort((s) => ({ k, dir: s.k === k ? -s.dir : -1 }))}>
        {label}
        {est ? <Est /> : null}
        {on ? <i>{sort.dir < 0 ? "▼" : "▲"}</i> : null}
      </button>
    </th>
  );
}
function sortRows(rows, sort, get) {
  const g = get || ((r, k) => r[k]);
  return [...rows].sort((a, b) => {
    const x = g(a, sort.k);
    const y = g(b, sort.k);
    if (typeof x === "string" || typeof y === "string") return sort.dir * String(x ?? "").localeCompare(String(y ?? ""), undefined, { numeric: true });
    return sort.dir * (num(x, -1e9) - num(y, -1e9));
  });
}
const PctBar = ({ v }) => {
  const p = pct100(v);
  if (p === null) return <span className="lg-pbar is-none">–</span>;
  return (
    <span className={`lg-pbar${p >= 55 ? " is-good" : p <= 45 ? " is-bad" : ""}`} title={`${p.toFixed(1)}%`}>
      <i style={{ width: `${Math.max(4, Math.min(100, p))}%` }} />
      <b>{Math.round(p)}</b>
    </span>
  );
};

function LinesTab({ an, side, setSide, userSide, roster, colors, teams, onIceIds, onCoach, live, ozKind }) {
  const [sort, setSort] = useState({ k: "order", dir: 1 });
  const lines = Array.isArray(an?.lines?.[side]) ? an.lines[side] : [];
  const order = ["F1", "F2", "F3", "F4", "D1", "D2", "D3", "PP1", "PP2", "PK1", "PK2"];
  const ice = new Set((onIceIds[side] || []).map(String));
  const rows = lines.map((l) => {
    const pids = (l.player_ids || []).map(String);
    const n = pids.filter((p) => ice.has(p)).length;
    return {
      ...l,
      order: order.indexOf(l.key) >= 0 ? order.indexOf(l.key) : 99,
      cfp: has(l.cf_pct) ? pct100(l.cf_pct) : share(l.cf, l.ca),
      xgp: has(l.xg_pct) ? pct100(l.xg_pct) : share(l.xgf, l.xga),
      gd: num(l.gf) - num(l.ga),
      ozp: share(l.oz_starts, l.dz_starts),
      onNow: pids.length > 0 && n >= Math.min(2, pids.length),
      names: pids.map((p) => surname(roster, p)).join(" · "),
    };
  });
  const sorted = sort.k === "order" ? sortRows(rows, { k: "order", dir: 1 }) : sortRows(rows, sort);
  const mine = side === userSide;
  return (
    <>
      <div className="lg-an__bar">
        <div className="lg-an__seg" role="radiogroup" aria-label="Team">
          {["home", "away"].map((s) => (
            <button key={s} type="button" role="radio" aria-checked={side === s} className={side === s ? "is-on" : ""} onClick={() => setSide(s)}>
              {teams?.[s]?.abbr || s}
              {s === userSide ? " (you)" : ""}
            </button>
          ))}
        </div>
        {mine ? (
          <span className="lg-an__acts">
            <button type="button" className="lg-btn is-ghost is-sm" disabled={!live} onClick={() => onCoach("shorten_bench", {})} title="Sit the 4th line and 3rd pair at even strength (F1–F3, D1–D2)">
              Shorten bench to F1–F3
            </button>
            <button type="button" className="lg-btn is-ghost is-sm" disabled={!live} onClick={() => onCoach("roll_lines", {})} title="Even ice time for all four lines">
              Roll all four
            </button>
          </span>
        ) : null}
      </div>
      {!rows.length ? (
        <p className="lg-empty">No line numbers yet — they build up as shifts are played.</p>
      ) : (
        <div className="lg-an__scroll">
          <table className="lg-tbl">
            <thead>
              <tr>
                <SortTh k="order" label="Line" sort={sort} setSort={setSort} />
                <th className="is-left">Players</th>
                <SortTh k="toi_sec" label="TOI" est sort={sort} setSort={setSort} />
                <SortTh k="shifts" label="Sh" est sort={sort} setSort={setSort} title="Shifts" />
                <SortTh k="cf" label="CF–CA" sort={sort} setSort={setSort} title="Shot attempts for / against with this line on" />
                <SortTh k="cfp" label="CF%" sort={sort} setSort={setSort} />
                <SortTh k="xgf" label="xGF–xGA" sort={sort} setSort={setSort} />
                <SortTh k="xgp" label="xG%" sort={sort} setSort={setSort} />
                <SortTh k="gd" label="GF–GA" sort={sort} setSort={setSort} />
                <SortTh k="ozp" label="OZ/DZ" sort={sort} setSort={setSort} title="Offensive / defensive zone faceoff starts" />
                <SortTh k="fatigue" label="Fat" est sort={sort} setSort={setSort} title="Average fatigue (estimated)" />
                {mine ? <th /> : null}
              </tr>
            </thead>
            <tbody>
              {sorted.map((l) => (
                <tr key={l.key} className={l.onNow ? "is-ice" : ""}>
                  <td>
                    <span className="lg-tbl__key" style={colors[side].chip}>
                      {l.key}
                    </span>
                    {l.onNow ? <span className="lg-tbl__on" title="On the ice now" /> : null}
                  </td>
                  <td className="is-left lg-tbl__names">{l.names || "–"}</td>
                  <td>{has(l.toi_sec) ? mmss(l.toi_sec) : "–"}</td>
                  <td>{has(l.shifts) ? l.shifts : "–"}</td>
                  <td>
                    {num(l.cf)}–{num(l.ca)}
                  </td>
                  <td>
                    <PctBar v={l.cfp} colors={colors} />
                  </td>
                  <td>
                    {fx(l.xgf, 2)}–{fx(l.xga, 2)}
                  </td>
                  <td>
                    <PctBar v={l.xgp} colors={colors} />
                  </td>
                  <td>
                    {num(l.gf)}–{num(l.ga)}
                  </td>
                  <td>
                    {num(l.oz_starts)}/{num(l.dz_starts)}
                  </td>
                  <td>
                    <Fatigue value={l.fatigue} />
                  </td>
                  {mine ? (
                    <td className="lg-tbl__act">
                      {isFDKey(l.key) ? (
                        <button type="button" className="lg-btn is-sm" disabled={!live} onClick={() => onCoach("next_line", { line: l.key })} title={`Send ${l.key} out for the next shift`}>
                          Next shift
                        </button>
                      ) : null}
                      {ozKind && /^F\d$/.test(l.key) ? (
                        <button type="button" className="lg-btn is-ghost is-sm" disabled={!live} onClick={() => onCoach(ozKind, { line: l.key })} title="Use this line for offensive-zone draws">
                          OZ draws
                        </button>
                      ) : null}
                    </td>
                  ) : null}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </>
  );
}

function PlayersTab({ an, side, setSide, userSide, roster, colors, teams, bench, onCoach, live }) {
  const [sort, setSort] = useState({ k: "toi_sec", dir: -1 });
  const [menu, setMenu] = useState(null);
  const all = an?.players && typeof an.players === "object" ? an.players : {};
  const benchBy = new Map((bench?.players || []).map((p) => [String(p.player_id), p]));
  const rows = Object.entries(all)
    .filter(([id, p]) => p && (p.side || roster.get(id)?.side) === side && upper(roster.get(id)?.pos) !== "G")
    .map(([id, p]) => {
      const r = roster.get(id) || {};
      const fo = num(p.fo_w) + num(p.fo_l);
      return {
        ...p,
        id,
        name: r.short || r.name || `#${id}`,
        number: r.number,
        pos: r.pos,
        cfp: has(p.cf_pct) ? pct100(p.cf_pct) : share(p.cf, p.ca),
        xgd: has(p.xgf) || has(p.xga) ? num(p.xgf) - num(p.xga) : null,
        fop: fo ? (100 * num(p.fo_w)) / fo : null,
        pts: has(p.pts) ? p.pts : num(p.g) + num(p.a),
      };
    });
  const sorted = sortRows(rows, sort);
  const mine = side === userSide;
  return (
    <>
      <div className="lg-an__bar">
        <div className="lg-an__seg" role="radiogroup" aria-label="Team">
          {["home", "away"].map((s) => (
            <button key={s} type="button" role="radio" aria-checked={side === s} className={side === s ? "is-on" : ""} onClick={() => setSide(s)}>
              {teams?.[s]?.abbr || s}
              {s === userSide ? " (you)" : ""}
            </button>
          ))}
        </div>
        {mine ? <span className="lg-note">Click one of your players to sit him or double-shift him.</span> : null}
      </div>
      {!rows.length ? (
        <p className="lg-empty">No player numbers yet.</p>
      ) : (
        <div className="lg-an__scroll">
          <table className="lg-tbl is-players">
            <thead>
              <tr>
                <SortTh k="name" label="Player" sort={sort} setSort={setSort} />
                <SortTh k="toi_sec" label="TOI" est sort={sort} setSort={setSort} />
                <SortTh k="shifts" label="Sh" est sort={sort} setSort={setSort} title="Shifts" />
                <SortTh k="avg_shift_sec" label="Avg" est sort={sort} setSort={setSort} title="Average shift" />
                <SortTh k="current_shift_sec" label="Now" est sort={sort} setSort={setSort} title="Current shift" />
                <SortTh k="pts" label="G-A-P" sort={sort} setSort={setSort} />
                <SortTh k="sog" label="SOG" sort={sort} setSort={setSort} />
                <SortTh k="cfp" label="CF%" sort={sort} setSort={setSort} />
                <SortTh k="xgd" label="xG±" sort={sort} setSort={setSort} />
                <SortTh k="plus_minus" label="+/-" sort={sort} setSort={setSort} />
                <SortTh k="hits" label="Hit" sort={sort} setSort={setSort} />
                <SortTh k="blocks" label="Blk" sort={sort} setSort={setSort} />
                <SortTh k="fop" label="FO%" sort={sort} setSort={setSort} />
                <SortTh k="fatigue" label="Fat" est sort={sort} setSort={setSort} />
                <SortTh k="rating_tonight" label="GS" sort={sort} setSort={setSort} title="Game score tonight, 0–10" />
              </tr>
            </thead>
            <tbody>
              {sorted.map((p) => {
                const b = benchBy.get(p.id) || {};
                const open = menu === p.id;
                const gs = has(p.rating_tonight) ? num(p.rating_tonight) : null;
                return (
                  <tr key={p.id} className={`${mine && live ? "is-click" : ""}${b.on_ice ? " is-ice" : ""}${open ? " is-open" : ""}`} onClick={() => mine && live && setMenu(open ? null : p.id)}>
                    <td className="is-left lg-tbl__player">
                      <span className="lg-tbl__num" style={colors[side].chip}>
                        {has(p.number) ? p.number : "–"}
                      </span>
                      {p.name}
                      {p.pos ? <small>{p.pos}</small> : null}
                      {open ? (
                        <span className="lg-tbl__menu" onClick={(e) => e.stopPropagation()}>
                          <button
                            type="button"
                            className="lg-btn is-ghost is-sm"
                            onClick={() => {
                              onCoach("bench_player", { player_id: p.id });
                              setMenu(null);
                            }}
                          >
                            {b.benched ? "Back in lineup" : "Sit him"}
                          </button>
                          <button
                            type="button"
                            className="lg-btn is-ghost is-sm"
                            onClick={() => {
                              onCoach("bench_player", { player_id: p.id, double_shift: !b.double_shift });
                              setMenu(null);
                            }}
                          >
                            {b.double_shift ? "End double-shift" : "Double-shift"}
                          </button>
                        </span>
                      ) : null}
                    </td>
                    <td>{has(p.toi_sec) ? mmss(p.toi_sec) : "–"}</td>
                    <td>{has(p.shifts) ? p.shifts : "–"}</td>
                    <td>{has(p.avg_shift_sec) ? `${Math.round(num(p.avg_shift_sec))}s` : "–"}</td>
                    <td className={num(p.current_shift_sec) > 60 ? "is-red" : num(p.current_shift_sec) > 45 ? "is-amber" : ""}>{num(p.current_shift_sec) > 0 ? `${Math.round(num(p.current_shift_sec))}s` : "–"}</td>
                    <td>
                      {num(p.g)}-{num(p.a)}-{num(p.pts)}
                    </td>
                    <td>{has(p.sog) ? p.sog : "–"}</td>
                    <td>{p.cfp === null ? "–" : `${Math.round(p.cfp)}%`}</td>
                    <td>{p.xgd === null ? "–" : signed(p.xgd, 2)}</td>
                    <td>{has(p.plus_minus) ? signed(p.plus_minus) : "–"}</td>
                    <td>{has(p.hits) ? p.hits : "–"}</td>
                    <td>{has(p.blocks) ? p.blocks : "–"}</td>
                    <td>{p.fop === null ? "–" : `${Math.round(p.fop)}%`}</td>
                    <td>
                      <Fatigue value={p.fatigue} />
                    </td>
                    <td>{gs === null ? "–" : <span className={`lg-gs${gs >= 7 ? " is-hi" : gs < 4 ? " is-lo" : ""}`}>{gs.toFixed(1)}</span>}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </>
  );
}

function TeamTab({ an, colors, teams }) {
  const h = an?.teams?.home;
  const a = an?.teams?.away;
  if (!h || !a) return <p className="lg-empty">Team numbers arrive with the next update from the sim.</p>;
  const ratio = (s) => {
    const m = /^(\d+)\s*\/\s*(\d+)$/.exec(String(s || ""));
    return m ? { n: Number(m[1]), d: Number(m[2]) } : null;
  };
  const rows = [];
  const add = (label, av, hv, aTxt, hTxt, title) => rows.push({ label, av: num(av), hv: num(hv), aTxt, hTxt, title });
  const fo = (t) => (num(t.fo_w) + num(t.fo_l) ? (100 * num(t.fo_w)) / (num(t.fo_w) + num(t.fo_l)) : null);
  const cfA = has(a.cf_pct) ? pct100(a.cf_pct) : share(a.cf, a.ca);
  const cfH = has(h.cf_pct) ? pct100(h.cf_pct) : share(h.cf, h.ca);
  if (cfA !== null || cfH !== null) add("CF%", cfA, cfH, pctTxt(cfA), pctTxt(cfH), `Shot attempts ${num(a.cf)}–${num(h.cf)}`);
  const xA = has(a.xg_pct) ? pct100(a.xg_pct) : share(a.xgf, a.xga);
  const xH = has(h.xg_pct) ? pct100(h.xg_pct) : share(h.xgf, h.xga);
  if (xA !== null || xH !== null) add("xG%", xA, xH, `${pctTxt(xA)} · ${fx(a.xgf, 2)}`, `${fx(h.xgf, 2)} · ${pctTxt(xH)}`);
  if (has(a.hdcf) || has(h.hdcf)) add("High-danger CF", a.hdcf, h.hdcf, num(a.hdcf), num(h.hdcf));
  if (has(a.sf) || has(h.sf)) add("Shots on goal", a.sf, h.sf, num(a.sf), num(h.sf));
  const ppA = ratio(a.pp);
  const ppH = ratio(h.pp);
  if (ppA || ppH) add("Power play", ppA ? ppA.n : 0, ppH ? ppH.n : 0, a.pp || "–", h.pp || "–");
  const pkA = ratio(a.pk);
  const pkH = ratio(h.pk);
  if (pkA || pkH) add("Penalty kill", pkA && pkA.d ? pkA.n / pkA.d : 0, pkH && pkH.d ? pkH.n / pkH.d : 0, a.pk || "–", h.pk || "–");
  const fA = fo(a);
  const fH = fo(h);
  if (fA !== null || fH !== null) add("Faceoffs", fA, fH, pctTxt(fA), pctTxt(fH), `${num(a.fo_w)}–${num(h.fo_w)} won`);
  if (has(a.pdo) || has(h.pdo)) add("PDO", a.pdo, h.pdo, fx(a.pdo, 1), fx(h.pdo, 1), "Shooting % + save %, luck indicator (100 = average)");
  if (has(a.hits) || has(h.hits)) add("Hits", a.hits, h.hits, num(a.hits), num(h.hits), "Counted from the play you see. They never change the score");
  if (has(a.takeaways) || has(h.takeaways)) add("Takeaways", a.takeaways, h.takeaways, num(a.takeaways), num(h.takeaways), "Counted from the play you see");
  if (has(a.giveaways) || has(h.giveaways)) add("Giveaways", a.giveaways, h.giveaways, num(a.giveaways), num(h.giveaways), "Counted from the play you see");
  if (has(a.blocks) || has(h.blocks)) add("Blocks", a.blocks, h.blocks, num(a.blocks), num(h.blocks));
  return (
    <div className="lg-mirror" style={{ "--st-home-bg": colors.home.kit, "--st-away-line": colors.away.trim }}>
      <div className="lg-mirror__head">
        <TeamChip side="away" colors={colors} teams={teams} />
        <span />
        <TeamChip side="home" colors={colors} teams={teams} />
      </div>
      {rows.map((r) => {
        const tot = Math.abs(r.av) + Math.abs(r.hv);
        const aw = tot ? (100 * Math.abs(r.av)) / tot : 50;
        return (
          <div key={r.label} className="lg-mirror__row" title={r.title}>
            <b className={r.av > r.hv ? "is-lead" : ""}>{r.aTxt}</b>
            <span className="lg-mirror__mid">
              <small>{r.label}</small>
              <span className="lg-mirror__bar">
                <i className="is-away" style={{ width: `${aw}%` }} />
                <i className="is-home" style={{ width: `${100 - aw}%` }} />
              </span>
            </span>
            <b className={r.hv > r.av ? "is-lead" : ""}>{r.hTxt}</b>
          </div>
        );
      })}
    </div>
  );
}

function GoaliesTab({ an, roster, colors, teams }) {
  const g = an?.goalies && typeof an.goalies === "object" ? Object.entries(an.goalies) : [];
  if (!g.length) return <p className="lg-empty">Goalie numbers arrive after the first shots.</p>;
  return (
    <div className="lg-an__scroll">
      <table className="lg-tbl">
        <thead>
          <tr>
            <th className="is-left">Goalie</th>
            <th>SA</th>
            <th>SV</th>
            <th>GA</th>
            <th>SV%</th>
            <th title="Expected goals against">xGA</th>
            <th title="Goals saved above expected">GSAx</th>
            <th title="High-danger save %">HDSV%</th>
          </tr>
        </thead>
        <tbody>
          {g.map(([id, x]) => {
            const s = x.side || roster.get(id)?.side || "home";
            return (
              <tr key={id}>
                <td className="is-left lg-tbl__player">
                  <TeamChip side={s} colors={colors} teams={teams} />
                  {roster.get(id)?.name || surname(roster, id)}
                </td>
                <td>{num(x.sa)}</td>
                <td>{num(x.sv)}</td>
                <td>{num(x.ga)}</td>
                <td>{has(x.sv_pct) ? fmtPct(x.sv_pct) : "–"}</td>
                <td>{fx(x.xga, 2)}</td>
                <td className={num(x.gsax) > 0.5 ? "is-good" : num(x.gsax) < -0.5 ? "is-bad" : ""}>{has(x.gsax) ? signed(x.gsax, 2) : "–"}</td>
                <td>{has(x.hd_sv_pct) ? fmtPct(x.hd_sv_pct) : "–"}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function MatchupsTab({ an, colors, teams, userSide }) {
  const m = an?.matchups || {};
  const now = m.on_ice_now || {};
  const top = Array.isArray(m.top) ? m.top : [];
  return (
    <div className="lg-match">
      <div className="lg-match__now">
        <small>On the ice now</small>
        <div>
          <span className="lg-tbl__key" style={colors.home.chip}>
            {teams?.home?.abbr} {now.home_line || "–"}
          </span>
          <b>vs</b>
          <span className="lg-tbl__key" style={colors.away.chip}>
            {teams?.away?.abbr} {now.away_line || "–"}
          </span>
        </div>
      </div>
      {top.length ? (
        <table className="lg-tbl">
          <thead>
            <tr>
              <th className="is-left">{teams?.home?.abbr}</th>
              <th className="is-left">{teams?.away?.abbr}</th>
              <th>
                TOI
                <Est />
              </th>
              <th title={`Shot-attempt share for ${teams?.home?.abbr || "home"} in this matchup`}>CF% {teams?.home?.abbr}</th>
            </tr>
          </thead>
          <tbody>
            {top.map((r, i) => (
              <tr key={`${r.home_line}-${r.away_line}-${i}`} className={r.home_line === now.home_line && r.away_line === now.away_line ? "is-ice" : ""}>
                <td className="is-left">{r.home_line}</td>
                <td className="is-left">{r.away_line}</td>
                <td>{has(r.toi_sec) ? mmss(r.toi_sec) : "–"}</td>
                <td>
                  <PctBar v={r.cf_pct_home} colors={colors} />
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      ) : (
        <p className="lg-empty">Matchups build up as lines face each other.</p>
      )}
      {userSide ? <p className="lg-note">Tip: send a line out with "Next shift" on the Lines tab when you like a matchup.</p> : null}
    </div>
  );
}

/** What an infraction is called on the ice, and what the bench shouts when there is no whistle. */
const CALL_WORD = { tripping: "TRIP", hooking: "HOOK", holding: "HOLD", slashing: "SLASH", high_sticking: "HIGH STICK", cross_checking: "CROSS-CHECK", roughing: "ROUGHING", interference: "INTERFERENCE", boarding: "BOARDING", too_many_men: "TOO MANY MEN" };
const YELLS = ["HEY REF!", "CALL THAT!", "ARE YOU BLIND?", "OPEN YOUR EYES!", "THAT'S TWO MINUTES!", "COME ON!"];

const AN_TABS = [
  ["lines", "Lines"],
  ["players", "Players"],
  ["team", "Team"],
  ["goalies", "Goalies"],
  ["matchups", "Matchups"],
  ["refs", "Refs"],
];
/** The officials' own page: who is working, how they call it, what they have called and what they have let go. */
function RefsTab({ crew, events, teams }) {
  const rows = (events || []).filter((e) => (e.type === "penalty" && !e.meta?.fight) || (e.type === "ref_error" && e.meta?.kind === "no_call"));
  const against = (e) => (e.type === "penalty" ? e.side || e.meta?.side : e.meta?.side === "home" ? "away" : "home");
  const count = (side, type) => rows.filter((e) => e.type === type && against(e) === side).length;
  return (
    <div className="lg-an__scroll lg-refs">
      <p className="lg-refs__crew">
        <b>{crew?.style || "Two referees"}</b>
        <span>{(crew?.names || []).join(" and ")}</span>
      </p>
      <table>
        <thead>
          <tr>
            <th>Against</th>
            <th>Called</th>
            <th>Let go</th>
          </tr>
        </thead>
        <tbody>
          {["away", "home"].map((s) => (
            <tr key={s}>
              <td>{teams?.[s]?.abbr || s}</td>
              <td>{count(s, "penalty")}</td>
              <td>{count(s, "ref_error")}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {rows.length ? (
        <ul>
          {[...rows].reverse().map((e) => (
            <li key={e.seq} className={e.type === "penalty" ? "is-called" : "is-missed"}>
              <b>{e.type === "penalty" ? "Called" : "Let go"}</b>
              <span>{e.description}</span>
            </li>
          ))}
        </ul>
      ) : (
        <p className="lg-empty">Nothing called and nothing missed yet.</p>
      )}
    </div>
  );
}

function StatsPanel({ crew, events, an, roster, colors, teams, userSide, bench, onIceIds, pinned, onPin, onClose, onCoach, live, ozKind }) {
  const [tab, setTab] = useState("lines");
  const [side, setSide] = useState(userSide || "home");
  return (
    <aside className={`lg-an${pinned ? " is-pinned" : ""}`} aria-label="Game analytics">
      <header className="lg-an__head">
        <h3>Analytics</h3>
        <nav className="lg-an__tabs">
          {AN_TABS.map(([k, label]) => (
            <button key={k} type="button" className={tab === k ? "is-on" : ""} onClick={() => setTab(k)}>
              {label}
            </button>
          ))}
        </nav>
        <button type="button" className={`lg-btn is-ghost is-sm${pinned ? " is-on" : ""}`} onClick={onPin} title={pinned ? "Unpin: float over the rink" : "Pin beside the rink"} aria-pressed={pinned}>
          {pinned ? "Pinned" : "Pin"}
        </button>
        <button type="button" className="lg-btn is-ghost is-sm" onClick={onClose} title="Close (S)">
          Close
        </button>
      </header>
      {an?.sample_note ? <p className="lg-an__note">{an.sample_note}</p> : null}
      {tab === "refs" ? (
        <RefsTab crew={crew} events={events} teams={teams} />
      ) : !an ? (
        <p className="lg-empty">Analytics arrive with the next update from the sim.</p>
      ) : tab === "lines" ? (
        <LinesTab an={an} side={side} setSide={setSide} userSide={userSide} roster={roster} colors={colors} teams={teams} onIceIds={onIceIds} onCoach={onCoach} live={live} ozKind={ozKind} />
      ) : tab === "players" ? (
        <PlayersTab an={an} side={side} setSide={setSide} userSide={userSide} roster={roster} colors={colors} teams={teams} bench={bench} onCoach={onCoach} live={live} />
      ) : tab === "team" ? (
        <TeamTab an={an} colors={colors} teams={teams} />
      ) : tab === "goalies" ? (
        <GoaliesTab an={an} roster={roster} colors={colors} teams={teams} />
      ) : (
        <MatchupsTab an={an} colors={colors} teams={teams} userSide={userSide} />
      )}
      <p className="lg-an__foot">
        Counts come from the game's events. TOI, shifts and fatigue are estimated from the on-ice track (<Est />).
      </p>
    </aside>
  );
}

/* ---------- coaching notifications ---------- */
function NotifCard({ n, onAct, onDismiss, live, more }) {
  const acts = Array.isArray(n.actions) ? n.actions.slice(0, 3) : [];
  return (
    <div className={`lg-ncard is-p${num(n.priority, 2)}`} role="alert">
      <div className="lg-ncard__top">
        <span className="lg-ncard__kind">{NOTIF_KIND_LABEL[n.kind] || n.label || "Coach"}</span>
        {more ? <span className="lg-ncard__more">+{more} more</span> : null}
        <button type="button" className="lg-ncard__x" onClick={() => onDismiss(n)} aria-label="Dismiss" title="Dismiss">
          ×
        </button>
      </div>
      <b className="lg-ncard__title">{n.title}</b>
      {n.body ? <p>{n.body}</p> : null}
      {acts.length ? (
        <div className="lg-ncard__acts">
          {acts.map((a, i) => (
            <button key={i} type="button" className={`lg-btn is-sm${i ? " is-ghost" : ""}`} disabled={!live || !a?.order?.kind} onClick={() => onAct(n, a)}>
              {a.label || KIND_LABEL[a?.order?.kind] || "Do it"}
            </button>
          ))}
        </div>
      ) : null}
    </div>
  );
}

function NotifLog({ list, statusOf, onAct, onDismiss, live, pauseCritical, setPauseCritical, onClose }) {
  const [kind, setKind] = useState("all");
  const kinds = [...new Set(list.map((n) => n.kind).filter(Boolean))];
  const rows = list.filter((n) => kind === "all" || n.kind === kind);
  const whenOf = (n) => {
    if (!has(n.t)) return "";
    const c = clockFromT(n.t);
    return `${periodName(c.period)} ${mmss(c.left)}`;
  };
  return (
    <div className="lg-nlog" role="dialog" aria-label="Coaching notifications">
      <header>
        <b>Coaching log</b>
        <button type="button" className="lg-btn is-ghost is-sm" onClick={onClose}>
          Close
        </button>
      </header>
      <label className="lg-check">
        <input type="checkbox" checked={pauseCritical} onChange={() => setPauseCritical(!pauseCritical)} /> Pause the game on critical decisions
      </label>
      {kinds.length > 1 ? (
        <div className="lg-nlog__filters">
          {["all", ...kinds].map((k) => (
            <button key={k} type="button" className={kind === k ? "is-on" : ""} onClick={() => setKind(k)}>
              {k === "all" ? "All" : NOTIF_KIND_LABEL[k] || k}
            </button>
          ))}
        </div>
      ) : null}
      {!rows.length ? (
        <p className="lg-empty">No coaching notes yet.</p>
      ) : (
        <ol className="lg-nlog__list">
          {rows.map((n) => {
            const st = statusOf(n);
            const acts = Array.isArray(n.actions) ? n.actions.slice(0, 3) : [];
            return (
              <li key={n.id} className={`is-p${num(n.priority, 1)} is-${st}`}>
                <div className="lg-nlog__meta">
                  <span>{whenOf(n)}</span>
                  <span>{NOTIF_KIND_LABEL[n.kind] || n.kind}</span>
                  <em className={`lg-nstat is-${st}`}>{st}</em>
                </div>
                <b>{n.title}</b>
                {n.body ? <p>{n.body}</p> : null}
                {st === "new" && acts.length ? (
                  <div className="lg-ncard__acts">
                    {acts.map((a, i) => (
                      <button key={i} type="button" className={`lg-btn is-sm${i ? " is-ghost" : ""}`} disabled={!live || !a?.order?.kind} onClick={() => onAct(n, a)}>
                        {a.label || "Do it"}
                      </button>
                    ))}
                    <button type="button" className="lg-btn is-ghost is-sm" onClick={() => onDismiss(n)}>
                      Dismiss
                    </button>
                  </div>
                ) : null}
              </li>
            );
          })}
        </ol>
      )}
    </div>
  );
}

/* ==========================================================================
   Screen
   ========================================================================== */
function ShooterPicker({ players, order, onSet, live }) {
  const list = players.filter((p) => upper(p.position || p.pos) !== "G");
  if (list.length < 3) return null;
  const pick = (i, id) => {
    const next = [0, 1, 2].map((k) => (k === i ? id : order[k] || ""));
    onSet(next.filter((x, k) => x && next.indexOf(x) === k));
  };
  return (
    <fieldset className="lg-shooters">
      <legend>Shootout order</legend>
      {[0, 1, 2].map((i) => (
        <select key={i} className="lg-select" value={order[i] || ""} disabled={!live || (i > 0 && !order[i - 1])} onChange={(e) => pick(i, e.target.value)} aria-label={`Shooter ${i + 1}`}>
          <option value="">{`${i + 1}. Coach picks`}</option>
          {list.map((p) => (
            <option key={p.player_id} value={String(p.player_id)}>
              {`${i + 1}. ${p.short || p.name}`}
            </option>
          ))}
        </select>
      ))}
    </fieldset>
  );
}

const DOCK_TABS = [
  ["coach", "Coach", "Lines, power play, game plan and goalie (L)"],
  ["game", "Plays", "Box score, big plays and picture settings"],
];
const TabIcon = ({ k }) => (
  <svg className="lg-tab__ico" viewBox="0 0 20 20" aria-hidden="true">
    {k === "coach" ? <path d="M3 5h14M3 10h14M3 15h14" /> : null}
    {k === "game" ? <path d="M4 3h12v14H4zM7 7h6M7 10h6M7 13h4" /> : null}
    {k === "stats" ? <path d="M3 16l4-5 3 3 7-9M3 3v14h14" /> : null}
  </svg>
);
const ordinal = (n) => {
  const v = n % 100;
  return `${n}${v >= 11 && v <= 13 ? "th" : ["th", "st", "nd", "rd"][n % 10] || "th"}`;
};
/** Short friendly text for a coach order (D8), never the server's technical sentence. */
function friendlyOrder(o) {
  const kind = o.kind;
  const p = o.payload || {};
  let what = KIND_LABEL[kind] || "Order";
  if (kind === "kick_ruling") return { status: "applied", text: firstSentence(o.effect || "The ruling is in", 70) };
  if (kind === "argue") return { status: o.status === "rejected" ? "rejected" : "applied", text: o.effect || o.reason || "You let him hear it" };
  if (kind === "challenge") return { status: o.status === "rejected" ? "rejected" : "applied", text: p.go ? "Challenge sent up" : "The goal stands" };
  if (kind === "shootout_order") return { status: o.status || "applied", text: (p.shooters || []).length ? "Shooters set" : "The coach picks the shooters" };
  if (kind === "tactics") {
    const key = Object.keys(p)[0];
    const def = [...TACTICS, ...SPECIAL].find((t) => t.key === key);
    const opt = def?.opts.find(([v]) => v === p[key]);
    if (def) what = `${def.label}: ${opt ? opt[1] : p[key]}`;
  } else if (kind === "pull_goalie") what = p.pull === false ? "Goalie back in" : "Goalie pulled";
  else if (kind === "next_line" && p.line) what = `${String(p.line).replace("F", "L")} up next`;
  else if ((kind === "roll_lines" || kind === "shorten_bench") && p.on === false) what = "Normal ice time";
  else if (kind === "blender" && p.on === false) what = "Original lines";
  else if (kind === "bench_player") what = p.double_shift ? "Double-shift" : p.double_shift === false ? "Double-shift off" : "Bench change";
  const st = o.status || "queued";
  if (st === "rejected") return { status: st, text: `${what} — not allowed${o.reason ? `: ${firstSentence(o.reason, 70)}` : ""}` };
  if (st === "applying") return { status: st, text: `${what} — applying…` };
  if (st === "applied") return { status: st, text: `${what} — in effect` };
  return { status: st, text: `${what} — at the next change` };
}
/** Chants only when they fit the game (crowd lines can lag the score). */
function chantFits(text, homeDiff) {
  const t = String(text || "");
  if (/one more|tie (it|this)|need one/i.test(t)) return homeDiff === -1;
  if (/comeback|come back/i.test(t)) return homeDiff < 0;
  if (/sweep|so easy|scoreboard/i.test(t)) return homeDiff >= 2;
  return true;
}
function parseDot(dot) {
  if (Array.isArray(dot) && dot.length >= 2) return [num(dot[0]), num(dot[1])];
  if (dot && typeof dot === "object" && has(dot.x)) return [num(dot.x), num(dot.y)];
  if (typeof dot === "string" && /cent/i.test(dot)) return [0, 0];
  return null;
}

export default function SimTracker({ sessionId: sessionIdProp, onExit }) {
  const sessionId = sessionIdProp || getFranchiseSessionId();

  // Server state (ahead of the viewer) and displayed state (at the playback head).
  const [server, setServer] = useState(null);
  const [disp, setDisp] = useState(null);
  const [events, setEvents] = useState([]);
  const [lines, setLines] = useState([]);
  const [gameSec, setGameSec] = useState(0); // game clock at the head (gc)
  const [headPt, setHeadPt] = useState(0); // presentation time at the head (coarse, ~1 Hz)
  const [onIce, setOnIce] = useState([]);
  const [phase, setPhase] = useState({ ph: "play", pos: null, zone: null });
  const [buffering, setBuffering] = useState(false);

  const [speed, setSpeed] = useState(1);
  useEffect(() => {
    try {
      window.dispatchEvent(new CustomEvent("nhl-live-sim", { detail: true }));
    } catch {
      /* ignore */
    }
    return () => {
      try {
        window.dispatchEvent(new CustomEvent("nhl-live-sim", { detail: false }));
      } catch {
        /* ignore */
      }
    };
  }, []);
  const readText = (k, ok, dflt) => {
    try {
      const v = window.localStorage.getItem(k);
      return ok.includes(v) ? v : dflt;
    } catch {
      return dflt;
    }
  };
  const writeText = (k, v) => {
    try {
      window.localStorage.setItem(k, v);
    } catch {
      /* ignore */
    }
  };
  const [watch, setWatchState] = useState(() => readText(WATCH_KEY, WATCH_MODES.map((m) => m[0]), "cut"));
  const setWatch = (v) => {
    setWatchState(v);
    writeText(WATCH_KEY, v);
  };
  const [replaysOn, setReplaysOn] = useState(() => readText(REPLAY_KEY, ["on", "off"], "on") === "on");
  const [angle, setAngle] = useState(() => readText(ANGLE_KEY, ["tv", "ice"], "tv"));
  const toggleAngle = () => {
    const next = angle === "ice" ? "tv" : "ice";
    writeText(ANGLE_KEY, next);
    setAngle(next);
  };
  const [fullRink, setFullRink] = useState(() => readText(FULLRINK_KEY, ["on", "off"], "off") === "on");
  const toggleReplays = () => {
    writeText(REPLAY_KEY, replaysOn ? "off" : "on");
    setReplaysOn(!replaysOn);
  };
  const pickView = (v) => {
    const a = v === "ice" ? "ice" : "tv";
    writeText(ANGLE_KEY, a);
    setAngle(a);
    if (v !== "ice") {
      writeText(FULLRINK_KEY, v === "full" ? "on" : "off");
      setFullRink(v === "full");
    }
  };
  const toggleFull = () => {
    writeText(FULLRINK_KEY, fullRink ? "off" : "on");
    setFullRink(!fullRink);
  };
  const [wipe, setWipe] = useState(null);
  const [sog, setSog] = useState({ home: 0, away: 0 });
  const [xg, setXg] = useState({ home: 0, away: 0, last: null });
  const [strength, setStrength] = useState("EV");
  const [held, setHeld] = useState(false);
  const [simToEnd, setSimToEnd] = useState(false);
  const [booting, setBooting] = useState(true);
  const [err, setErr] = useState("");
  const [saveState, setSaveState] = useState("saving");
  const [confirm, setConfirm] = useState(null);
  const [lastOrder, setLastOrder] = useState(null);
  const [toast, setToast] = useState(null);
  const [dismissed, setDismissed] = useState(() => new Set());
  const [celebration, setCelebration] = useState(null);
  const [scorer, setScorer] = useState(null);
  const [stop, setStop] = useState(null);
  const [foWin, setFoWin] = useState(null);
  const [danger, setDanger] = useState(null);
  const [hit, setHit] = useState(null);
  const [trick, setTrick] = useState(null);
  const [aside, setAside] = useState(null); // the small thing that just happened around the play
  const [playOn, setPlayOn] = useState(null); // the drawn play a team is running right now
  const [ruling, setRuling] = useState(null); // a challenge: under review, then the ruling
  const [refCall, setRefCall] = useState(null); // the officials got one wrong
  const [delayed, setDelayed] = useState(null);
  const [arm, setArm] = useState(null); // a delayed offside or an icing that is not settled yet
  const [puckLoose, setPuckLoose] = useState(false);
  const [onPuck, setOnPuck] = useState(null); // whose face is up: the last man to really have it
  const [shapes, setShapes] = useState(null); // power play and penalty kill, by name
  const [statPop, setStatPop] = useState(null);
  const [replay, setReplay] = useState(null);
  const [tapeLook, setTapeLook] = useState({ run: true, rate: 0.5, cam: "tv" }); // the replay you opened yourself
  const [periodCard, setPeriodCard] = useState(null);
  const [banner, setBanner] = useState(null);
  const [intro, setIntro] = useState(false);
  const [oddity, setOddity] = useState(null); // glass coming down, a fan on the ice: play waits while it is shown
  const [goalPulse, setGoalPulse] = useState(0);
  const [hornPulse, setHornPulse] = useState(0);
  const [lang, setLang] = useState(readLang);
  const [soundOn, setSoundOn] = useState(false);
  const [aiVoice,setAiVoice]=useState(false);
  const [soundMenu, setSoundMenu] = useState(false);
  const [prefs, setPrefs] = useState(readSoundPrefs);
  const [drawer, setDrawer] = useState(null);
  const [help, setHelp] = useState(false);
  const [pullArmed, setPullArmed] = useState(false);
  const [ttsStatus, setTtsStatus] = useState(null);
  const [puckDropped, setPuckDropped] = useState(false);
  const [statsOpen, setStatsOpen] = useState(false);
  const [statsPinned, setStatsPinned] = useState(false);
  const readFlag = (k) => {
    try {
      return window.localStorage.getItem(k) === "1";
    } catch {
      return false;
    }
  };
  const writeFlag = (k, v) => {
    try {
      window.localStorage.setItem(k, v ? "1" : "0");
    } catch {
      /* ignore */
    }
  };
  const [names, setNamesState] = useState(() => {
    try {
      const v = window.localStorage.getItem(NAMES_KEY);
      return v === "off" || v === "all" ? v : "key";
    } catch {
      return "key";
    }
  });
  const setNames = (v) => {
    setNamesState(v);
    try {
      window.localStorage.setItem(NAMES_KEY, v);
    } catch {
      /* ignore */
    }
  };
  const [pauseCritical, setPauseCriticalState] = useState(() => readFlag(PAUSE_CRIT_KEY));
  const [nStatus, setNStatus] = useState({});
  const [cards, setCards] = useState([]);
  const [logOpen, setLogOpen] = useState(false);
  const [logSeen, setLogSeen] = useState(() => new Set());
  const seenNotif = useRef(new Set());
  const cardAt = useRef(new Map());

  const serverRef = useRef(null);
  const leadRef = useRef(0);
  const sinceRef = useRef(0);
  const speedRef = useRef(speed);
  const watchRef = useRef(watch);
  watchRef.current = watch;
  const replaysRef = useRef(replaysOn);
  replaysRef.current = replaysOn;
  const userSideRef = useRef(null);
  const heldRef = useRef(held);
  const introRef = useRef(false);
  const hushRef = useRef(() => {});
  const langRef = useRef(lang);
  const simToEndRef = useRef(false);
  const soundRef = useRef(false);
  const sfxRef = useRef(() => {});
  const songRef = useRef(() => {});
  const rinkApi = useRef(null);
  const mapRef = useRef(null);
  const timers = useRef({});
  const rosterRef = useRef(new Map());
  const colorsRef = useRef(null);
  const mineRef = useRef(null); // which side is yours
  const clipsRef = useRef(new Map());
  const seenLines = useRef(new Set());
  const seenEvents = useRef(new Set());
  const eventsRef = useRef(events);
  eventsRef.current = events;
  const pb = useRef({
    head: 0,
    vel: 0,
    bufferedTo: 0,
    simGame: 0,
    frames: [],
    hasMotion: false,
    started: false,
    pendEvents: [],
    pendLines: [],
    pendSnaps: [],
    fetching: false,
    lastFetch: 0,
    backoffUntil: 0,
    sig: "",
    shownSec: -1,
    shownPt: -1,
    ph: "play",
    pos: null,
    zone: null,
    gc: 0,
    buffering: false,
    sides: new Map(),
    ready: false,
    lastCarrier: null,
    marks: [], // everything worth watching, seen or still to come
    rush: {},
    fxAt: 0,
    spat: 0,
    freeze: 0,
    sound: {},
    sog: { home: 0, away: 0 },
    pens: [],
    mp: "EV",
    leaving: new Set(),
    wantMore: false,
    jumpAt: 0,
    lastStopReason: null,
    lastStopPt: -1e9,
    stopCount: 0,
    foDot: null,
    pk: null,
    replay: null,
    pendingReplay: null,
    lastSaveReplay: -1e9,
    lastPopGc: -1e9,
    shots: new Map(),
    posOut: new Map(),
    shiftStart: new Map(),
    liveSig: "",
  });
  speedRef.current = speed;
  heldRef.current = held;
  introRef.current = intro || !!oddity || drawer === "coach" || !!confirm; // the game waits while you are at the coaching board
  langRef.current = lang;
  simToEndRef.current = simToEnd;
  soundRef.current = soundOn && prefs.voice && !aiVoice;

  const flash = useCallback((key, fn, ms) => {
    clearTimeout(timers.current[key]);
    timers.current[key] = setTimeout(fn, ms);
  }, []);
  // A chance tag never outlives its moment (one got stuck on the net for a whole period).
  useEffect(() => {
    if (!danger) return undefined;
    const k = danger.key;
    const id = setTimeout(() => setDanger((d) => (d && d.key === k ? null : d)), 1900);
    return () => clearTimeout(id);
  }, [danger]);
  useEffect(
    () => () => {
      Object.values(timers.current).forEach(clearTimeout);
      clipsRef.current.forEach((r) => r.url && URL.revokeObjectURL(r.url));
    },
    []
  );

  /* ---------- neural clip prefetch (lines arrive ahead of reveal) ---------- */
  const prefetchClip = useCallback((line, at) => {
    const src = line.audio_url ? resolveAudioUrl(line.audio_url) : line.audio_key ? liveTtsUrl(line.audio_key) : "";
    const clips = clipsRef.current;
    if (!src || !has(line.id)) return;
    if (clips.get(line.id)?.src === src) return;
    const rec = { state: "loading", url: null, src };
    clips.set(line.id, rec);
    let tries = 0;
    const go = async () => {
      tries += 1;
      try {
        // How soon it is needed, so the voices are made in the order they are spoken. One that is over is let go.
        // A story keeps: it may be told a while after its moment.
        const past = pb.current.head - num(at, pb.current.head);
        const late = past > 0 && LONG_LINE.has(line.kind) ? Math.max(0, past - 40) : past;
        const own = src.includes("/live/tts/");
        const r = await fetch(own ? `${src}${src.includes("?") ? "&" : "?"}need=${(-late).toFixed(1)}` : src);
        if (r.status === 202 && late > 5) {
          rec.state = "failed";
          return;
        }
        if (r.status === 202) {
          if (tries < 90) setTimeout(go, tries < 25 ? 350 : 900);
          else rec.state = "failed";
          return;
        }
        if (!r.ok) {
          rec.state = "failed";
          return;
        }
        const blob = await r.blob();
        rec.url = URL.createObjectURL(blob);
        rec.state = "ready";
      } catch {
        if (tries < 3) setTimeout(go, 700);
        else rec.state = "failed";
      }
    };
    go();
    while (clips.size > 160) {
      const k = clips.keys().next().value;
      const old = clips.get(k);
      if (old?.url) URL.revokeObjectURL(old.url);
      clips.delete(k);
    }
  }, []);

  /* ---------- intake ---------- */
  const mergeServer = useCallback((s) => {
    if (!s || typeof s !== "object") return;
    const next = { ...(serverRef.current || {}), ...s };
    serverRef.current = next;
    setServer(next);
  }, []);

  const queueSnapshot = useCallback(
    (s, at) => {
      if (!s || typeof s !== "object") return;
      const P = pb.current;
      P.pendSnaps.push({ t: num(at, P.head), s });
      P.pendSnaps.sort((a, b) => a.t - b.t);
      if (Array.isArray(s.commentary)) {
        s.commentary.forEach((c) => {
          if (!c || !has(c.id) || seenLines.current.has(c.id)) return;
          seenLines.current.add(c.id);
          P.pendLines.push({ ...c, _t: ptOf(c, num(at, P.head)) });
          if (c.audio_url || c.audio_key) prefetchClip(c, ptOf(c, num(at, P.head)));
        });
        P.pendLines.sort((a, b) => a._t - b._t || num(a.seq) - num(b.seq));
      }
    },
    [prefetchClip]
  );

  const queueEvents = useCallback((list) => {
    if (!Array.isArray(list)) return;
    const P = pb.current;
    list.forEach((e) => {
      if (!e || seenEvents.current.has(e.seq)) return;
      seenEvents.current.add(e.seq);
      const ev = { ...e, _p: ptOf(e) };
      P.pendEvents.push(ev);
      P.marks.push(ev);
    });
    P.pendEvents.sort((a, b) => a._p - b._p || num(a.seq) - num(b.seq));
  }, []);

  const appendFrames = useCallback((frames) => {
    const P = pb.current;
    if (!frames.length) return;
    const lastP = P.frames.length ? P.frames[P.frames.length - 1]._p : -Infinity;
    const add = [];
    for (const f of frames) {
      if (!f) continue;
      const p = ptOf(f, NaN);
      if (!Number.isFinite(p) || p <= lastP + 1e-6) continue;
      add.push({ ...f, _p: p, _g: has(f.gc) ? num(f.gc) : num(f.t, p) });
    }
    if (!add.length) return;
    if (!P.started) {
      // First real frames: start the head at the first one (pt can differ from the game clock).
      P.head = add[0]._p;
      P.fxAt = P.head;
      P.started = true;
    }
    P.frames.push(...add);
    P.marks.push(...findRushes(add, P.rush));
  }, []);

  /* ---------- boot ---------- */
  useEffect(() => {
    let dead = false;
    (async () => {
      setBooting(true);
      let s = null;
      try {
        s = await liveStart(sessionId, { lang: langRef.current });
      } catch (e) {
        try {
          s = await liveState(sessionId);
        } catch {
          if (!dead) setErr(errMsg(e, "Could not start the live game."));
        }
      }
      if (dead) return;
      if (s) {
        const P = pb.current;
        const t0 = num(s.clock?.sec_elapsed_game);
        // Joining a game under way: playback runs on presentation time (stoppages included), not on the game clock.
        const p0 = num(s.pt, t0);
        P.head = p0;
        P.bufferedTo = p0;
        P.simGame = t0;
        P.joined = t0 > 1;
        P.gc = t0;
        P.ready = true;
        // Shots so far, when joining a game already under way. From here on every shot is counted as it is seen.
        P.sog = { home: num(s.stats?.home?.sog ?? s.shots?.home), away: num(s.stats?.away?.sog ?? s.shots?.away) };
        setSog({ ...P.sog });
        setXg({ home: num(s.xg?.home), away: num(s.xg?.away), last: null });
        const old = (Array.isArray(s.commentary) ? s.commentary : []).filter((c) => c && has(c.id));
        old.forEach((c) => seenLines.current.add(c.id));
        // Notes that already exist when we attach go to the log only, already read.
        const oldN = (Array.isArray(s.notifications) ? s.notifications : []).filter((n) => n && has(n.id)).map((n) => n.id);
        oldN.forEach((id) => seenNotif.current.add(id));
        setLogSeen(new Set(oldN));
        setLines(old.slice(-MAX_LINES).map((c) => ({ ...c, _at: 0 })));
        if (Number.isFinite(Number(s.seq))) sinceRef.current = Number(s.seq);
        // Only the picture of this moment: after a skipped period the last stored one can be from long ago.
        const recent = convertTracking(s.tracking?.frames || []).filter((f) => Math.abs(num(f.t, NaN) - p0) < 20);
        if (recent.length) appendFrames(recent.map((f) => ({ ...f, gc: t0 - (p0 - f.t) })));
        P.head = p0;
        mergeServer(s);
        setDisp({ ...s, _p: p0 });
        // Joining late: pick up what already happened, so big plays, period cards and stars cover the whole game.
        if (t0 > 1) {
          try {
            const got = await liveEvents(sessionId, 0);
            const past = (got?.events || []).filter((e) => e && num(e.seq) <= num(s.seq)).map((e) => ({ ...e, _p: ptOf(e) }));
            if (!dead && past.length && !got.gap) {
              P.gSaves = new Map();
              P.gShots = new Map();
              past.forEach((e) => {
                seenEvents.current.add(e.seq);
                const out = upper(e.outcome);
                if (e.type !== "goal" && !(e.type === "attempt" && out === "SAVED")) return;
                const g = String(e.goalie_id ?? e.goalie_name ?? "");
                P.gShots.set(g, (P.gShots.get(g) || 0) + 1);
                if (e.type !== "goal") P.gSaves.set(g, (P.gSaves.get(g) || 0) + 1);
                const k = String(e.shooter_id ?? e.shooter_name ?? "");
                P.shots.set(k, (P.shots.get(k) || 0) + 1);
              });
              const shot = [...past].reverse().find((e) => (e.type === "attempt" || e.type === "goal") && e.side);
              if (shot) setXg((x) => (x.last ? x : { ...x, last: lastShot(shot) }));
              setEvents((prev) => [...past, ...prev].slice(-MAX_EVENTS));
              P.joined = false;
            }
          } catch {
            /* the game still plays; only the look back is missing */
          }
        }
        setGameSec(t0);
        // Pregame intro (E5) for a fresh game; the buffer keeps filling behind it.
        if (t0 <= 1 && !s.final && s.status !== "final") setIntro(true);
      }
      setBooting(false);
    })();
    return () => {
      dead = true;
    };
  }, [sessionId, mergeServer, appendFrames]);

  // Voice engine status (D23).
  useEffect(() => {
    let dead = false;
    let id = 0;
    const poll = async () => {
      let up = false;
      try {
        const st = await liveTtsStatus();
        up = st?.worker === "up";
        if (!dead) setTtsStatus(st || null);
      } catch {
        if (!dead) setTtsStatus({ worker: "down", engine: "browser" });
      }
      if (!dead) id = setTimeout(poll, up ? 30000 : 4000);      // the voices take a few seconds to wake up
    };
    poll();
    return () => {
      dead = true;
      clearTimeout(id);
    };
  }, []);

  const srvStatus = server?.status;
  const serverFinal = srvStatus === "final" || srvStatus === "committed" || !!server?.final;
  const serverPaused = srvStatus === "paused";
  const serverInt = (srvStatus === "intermission" || !!server?.clock?.intermission) && !puckDropped;

  /* ---------- fetch (never blocks rendering) ---------- */
  const fetchRef = useRef(async () => {});
  fetchRef.current = async () => {
    const P = pb.current;
    P.fetching = true;
    P.lastFetch = performance.now();
    const before = P.bufferedTo;
    try {
      // until_t is game time on the server; the buffer is measured in presentation time.
      // Pace by presentation time when the server supports it: stoppages, skate-outs and celebrations
      // freeze the game clock, so asking by game time alone can stall the buffer at 0:00.
      const body = {
        until_t: P.simGame + chunkSec(speedRef.current, watchRef.current),
        until_pt: Math.max(P.bufferedTo, P.head) + chunkSec(speedRef.current, watchRef.current),
        since_seq: sinceRef.current,
        lang: langRef.current,
      };
      const toEnd = simToEndRef.current;
      if (toEnd) body.sim_to_end = true;
      const res = await liveAdvance(sessionId, body);
      const lite = res?.snapshot_lite || null;
      const m = res?.motion;
      queueEvents(res?.events);
      if (Number.isFinite(Number(res?.last_seq))) sinceRef.current = Number(res.last_seq);
      const liteT = num(lite?.clock?.sec_elapsed_game, P.simGame);
      P.simGame = Math.max(P.simGame, liteT);
      if (m && Array.isArray(m.frames) && m.frames.length) {
        P.hasMotion = true;
        appendFrames(m.frames);
        if (P.frames.length) P.bufferedTo = Math.max(P.bufferedTo, P.frames[P.frames.length - 1]._p);
      } else {
        // Fallback: no motion track. Play the span on the server clock with whatever tracking frames came back.
        if (!P.hasMotion && lite?.tracking?.frames?.length) appendFrames(convertTracking(lite.tracking.frames));
        P.bufferedTo = Math.max(P.bufferedTo, P.hasMotion ? P.bufferedTo : liteT);
      }
      // The horn (period end / final) can be timed a few seconds after the last movement frame.
      // Stretch the buffer to cover every queued event so playback reaches it instead of stalling at 0:00.
      if (P.pendEvents.length && (lite?.status === "intermission" || lite?.clock?.intermission || lite?.status === "final" || lite?.final)) {
        P.bufferedTo = Math.max(P.bufferedTo, P.pendEvents[P.pendEvents.length - 1]._p + 0.3);
      }
      if (lite) {
        mergeServer(lite);
        queueSnapshot(lite, P.bufferedTo);
      }
      const ended = lite?.status === "final" || !!lite?.final || (res?.events || []).some((e) => e?.type === "final");
      if (ended) {
        try {
          const full = await liveState(sessionId);
          mergeServer(full);
          queueSnapshot(full, P.bufferedTo);
        } catch {
          /* keep lite */
        }
        if (serverRef.current?.status !== "final" && !serverRef.current?.final) mergeServer({ status: "final" });
      }
      if (toEnd) {
        P.head = P.bufferedTo;
        P.vel = 0;
        P.replay = null;
        P.pendingReplay = null;
        setReplay(null);
      }
      if (P.bufferedTo <= before + 1e-6) P.backoffUntil = performance.now() + 1000;
      setErr("");
    } catch (e) {
      P.backoffUntil = performance.now() + (e?.response?.status === 409 ? 400 : 2000);
      if (e?.response?.status !== 409) setErr(errMsg(e, "The sim didn't answer. Retrying…"));
    } finally {
      P.fetching = false;
    }
  };
  const intRef = useRef(false);
  const canFetchRef = useRef(false);
  intRef.current = serverInt;
  canFetchRef.current = !!server && !booting && !serverFinal && !serverPaused && !serverInt && !held && !server?.coach?.hold;

  /* ---------- the goal tape: your own goals are kept for good (GM Office, Goal tapes) ---------- */
  const tapeRef = useRef(() => {});
  tapeRef.current = (e) => {
    const P = pb.current;
    const fs = P.frames.filter((f) => f._p >= e._p - 8 && f._p <= e._p + 1.6 && Array.isArray(f.pk) && Array.isArray(f.p));
    if (fs.length < 25) return;
    const t0 = fs[0]._p;
    const tm = serverRef.current?.teams || {};
    const ids = new Set(fs.flatMap((f) => f.p.map((r) => String(r[0]))));
    const men = [...ids].map((id) => [id, Object.fromEntries(Object.entries(rosterRef.current.get(id) || {}).filter(([, v]) => typeof v === "number" || typeof v === "boolean" || (typeof v === "string" && v.length < 60)))]);
    const club = (t) => ({ id: t?.id ?? t?.team_id, abbr: t?.abbr, name: t?.name });
    const key = Math.max(0, fs.findIndex((f) => f._p >= e._p - 0.05));
    gmOfficeAction({
      action: "tapes", do: "tape", key, spot: fs[Math.max(0, key - 8)].pk, mark: String(e.shooter_id ?? ""),
      frames: fs.map((f) => ({ t: Math.round((f._p - t0) * 100) / 100, p: f.p.map((r) => r.slice(0, 5)), pk: f.pk, pz: f.pz || 0, c: f.c ?? null })),
      roster: Object.fromEntries(men), teams: { home: club(tm.home), away: club(tm.away) }, colors: colorsRef.current,
      meta: { scorer: e.shooter_name, scorer_id: String(e.shooter_id ?? ""), goalie: e.goalie_name, assists: e.assist_names, how: e.meta?.shot_type || "", strength: e.strength, clock: e.clock, period: e.period,
        home: tm.home?.abbr, away: tm.away?.abbr, home_score: e.score_after?.home, away_score: e.score_after?.away },
    }).catch(() => {});
  };

  /* ---------- reveal (events, lines, snapshots) at the head ---------- */
  const revealRef = useRef(() => {});
  revealRef.current = (head, quiet = false) => {
    const P = pb.current;
    const evs = [];
    while (P.pendEvents.length && P.pendEvents[0]._p <= head + 1e-6) evs.push(P.pendEvents.shift());
    const ls = [];
    while (P.pendLines.length && P.pendLines[0]._t <= head + 1e-6) ls.push({ ...P.pendLines.shift(), _at: quiet ? 0 : Date.now() });
    let snap = null;
    let snapAt = 0;
    while (P.pendSnaps.length && P.pendSnaps[0].t <= head + 1e-6) {
      const q = P.pendSnaps.shift();
      snap = { ...(snap || {}), ...q.s };
      snapAt = q.t;
    }
    if (evs.length) {
      setEvents((prev) => {
        const all = [...prev, ...evs.filter((e) => e.type !== "detail")];
        const old = all.length - MAX_EVENTS;
        return old > 0 ? all.filter((e, i) => i >= old || e.type === "goal" || e.type === "shootout_attempt" || e.type === "penalty") : all;
      });
      const tm = serverRef.current?.teams || {};
      const sfx = quiet ? () => {} : sfxRef.current;
      for (const e of evs) {
        const type = e.type;
        if (type === "detail") {
          if (quiet || speedRef.current > 4) continue;
          const m = e.meta || {};
          rinkApi.current?.effect("detail", { id: m.player_id, who: m.who, side: m.side, act: m.act, poses: m.poses });
          const crowd = m.who === "crowd" || m.who === "crew" || m.who === "pa" || m.who === "ref" || m.who === "linesman";
          setAside({ key: e.seq, side: m.side, abbr: crowd ? "" : e.team_abbr, text: e.description });
          flash("aside", () => setAside(null), 4600);
          continue;
        }
        // The loudspeakers: goals after the celebration, everything else a beat after the call.
        if (!quiet && langRef.current === "en" && speedRef.current <= 2) {
          const said = announce(e, tm, (id) => rosterRef.current.get(String(id ?? ""))?.number);
          if (said) {
            P.pendLines.push({ id: `pa${e.seq}`, speaker: "pa", kind: "pa", profile: "calm", priority: 2, lang: "en", text: said, tts_text: said, seq: e.seq, _t: e._p + (type === "goal" ? 8 : 3) });
            P.pendLines.sort((a, b) => a._t - b._t || num(a.seq) - num(b.seq));
          }
        }
        // Rulings and officials' mistakes are always shown, even when the picture jumps the dead time they came in.
        if (type === "ref_error" && !simToEndRef.current) {
          setRefCall({ key: e.seq, kind: e.meta?.kind, text: e.description });
          flash("refcall", () => setRefCall(null), 4200);
        } else if (type === "review" && !simToEndRef.current) {
          // the picture stands still while the officials look; the ruling stays up over whatever comes next (the penalty, the draw)
          const said = { reason: e.meta?.won ? "nogoal" : "goalstands", side: e.side, call: e.meta?.why, key: e.seq, p: e._p };
          P.look = true;
          const told = []; // nobody says how it ended before the officials do
          for (let i = ls.length - 1; i >= 0; i -= 1) if (ls[i].seq === e.seq) told.push(...ls.splice(i, 1));
          setRuling({ ...said, reason: "underreview", key: `u${e.seq}` });
          flash("ruling", () => {
            P.look = false;
            setRuling(said);
            told.forEach((l) => P.pendLines.unshift({ ...l, _t: P.head }));
            flash("ruling", () => setRuling(null), 4200);
          }, 2800);
        }
        // Facts first: these count whether or not the moment was shown.
        if (type === "goal" || (type === "attempt" && upper(e.outcome) === "SAVED")) {
          if (e.side) P.sog[e.side] += 1;
          setSog({ ...P.sog });
        }
        if ((type === "goal" || type === "attempt") && e.side) setXg((x) => ({ ...x, [e.side]: num(x[e.side]) + num(e.xg), last: lastShot(e) }));
        if (type === "penalty") P.lastCall = e.meta?.infraction;
        if (type === "penalty" && !e.meta?.fight) P.pens.push({ side: e.side, end: num(e.t) + num(e.meta?.duration_sec, num(e.meta?.minutes, 2) * 60), len: num(e.meta?.duration_sec, num(e.meta?.minutes, 2) * 60), id: String(e.meta?.player_id ?? "") });
        else if (type === "penalty_end") {
          const at = P.pens.findIndex((p) => p.id === String(e.meta?.player_id ?? ""));
          if (at >= 0) P.pens.splice(at, 1);
          const back = rosterRef.current.get(String(e.meta?.player_id ?? ""));
          if (!quiet && back && e.meta?.reason === "expired" && e.meta?.manpower_restored) {
            setTrick({ key: e.seq, side: back.side, text: `${back.last || back.name} is back · Even strength` });
            flash("trick", () => setTrick(null), 2600);
          }
        }
        if (quiet && type !== "period_end" && type !== "goal" && type !== "final") {
          if (type === "stoppage") P.lastStopReason = e.meta?.reason || "whistle";
          continue;
        }
        if (type === "stoppage") {
          if (["glass_broken", "fan_on_ice"].includes(e.meta?.reason)) setOddity({ kind: e.meta.reason, booth: e.meta.booth || [], key: e.seq });
          P.lastStopReason = e.meta?.reason || "whistle";
          P.lastStopPt = e._p;
          P.stopInfo = { reason: P.lastStopReason, side: e.side || e.meta?.side, who: rosterRef.current.get(String(e.meta?.player_id ?? ""))?.last, key: e.seq, p: e._p };
          if (STOP_PHASES.has(P.ph) && P.ph !== "goal") setStop(P.stopInfo);
          if (P.lastStopReason !== "penalty") setDelayed(null);
        } else if (type === "faceoff") {
          const d = parseDot(e.meta?.dot) || parseDot(e.meta?.location) || (P.pk ? [P.pk[0], P.pk[1]] : [0, 0]);
          P.foDot = d;
          const w = e.meta?.winner_side || (e.meta?.winner === "home" || e.meta?.winner === "away" ? e.meta.winner : null);
          if (w) {
            setFoWin({ side: w, key: e.seq });
            flash("fowin", () => setFoWin(null), 2200);
          }
          songRef.current(null);
        } else if (type === "penalty_shot") {
          P.lastStopReason = "penalty_shot";
          P.lastStopPt = e._p;
          P.stopInfo = { reason: "penalty_shot", side: e.side, who: e.meta?.shooter_short, victim: e.meta?.player_short, key: e.seq, p: e._p };
          setStop(P.stopInfo);
        } else if (type === "review") {
          P.lastStopReason = "review";
          P.lastStopPt = e._p;
          P.stopInfo = { reason: e.meta?.won ? "nogoal" : "goalstands", side: e.side, call: e.meta?.why, key: e.seq, p: e._p };
          if (e.meta?.won) {
            setScorer(null);
            songRef.current(null);
          }
        } else if (type === "delayed_penalty" || (type === "penalty" && e.meta?.delayed)) {
          setDelayed({ side: e.side });
        } else if (type === "penalty" && e.meta?.fight) {
          P.lastStopReason = "fight";
          P.lastStopPt = e._p;
          P.stopInfo = { reason: "fight", side: e.side, who: e.meta.player_short, victim: e.meta.rival_short, key: e.seq, p: e._p };
          setStop(P.stopInfo);
        } else if (type === "penalty") {
          setDelayed(null);
          P.lastStopReason = "penalty";
          P.lastStopPt = e._p;
          P.stopInfo = { reason: "penalty", side: e.side, call: e.meta?.infraction, who: e.meta?.player_short, victim: e.meta?.victim_short, minutes: num(e.meta?.minutes, 2), key: e.seq, p: e._p };
          setStop(P.stopInfo);
          const f = P.foul && e._p - P.foul.p < 24 ? P.foul : null;
          const from = f ? f.p - 2.4 : e._p - 3;
          if (f && !quiet && replaysRef.current && speedRef.current <= 4 && !simToEndRef.current)
            P.pendingReplay = { kind: "penalty", at: e._p + 2.6, from, to: f.p + 1.3, anchor: e._p, who: String(e.meta?.player_id ?? f?.who ?? ""), call: e.meta?.infraction };
          P.foul = null;
        } else if (type === "trick") {
          setTrick({ key: e.seq, side: e.side || e.meta?.side, text: `${TRICK_LABEL[e.meta?.move] || String(e.meta?.move || "Trick play").replace(/_/g, " ")} · ${e.meta?.player_name || ""}` });
          flash("trick", () => setTrick(null), 2600);
        } else if (type === "shootout_attempt") {
          const hit = upper(e.outcome) === "GOAL";
          const tally = `${tm.away?.abbr || "AWY"} ${num(e.meta?.so_away)} – ${num(e.meta?.so_home)} ${tm.home?.abbr || "HME"}`;
          if (hit) {
            setCelebration({ seq: e.seq, side: e.side, abbr: tm[e.side]?.abbr || "", score: `Shootout ${tally}` });
            flash("celeb", () => setCelebration(null), 1700);
            setGoalPulse((n) => n + 1);
            if (e.side === "home") setHornPulse((n) => n + 1);
          }
          setBanner(`${surnameOf(e.shooter_name)} ${hit ? "scores" : "is stopped"}`);
          flash("banner", () => setBanner(null), 4200);
        } else if (type === "hit") {
          if (e.meta?.big) {
            const who = rosterRef.current.get(String(e.meta?.hitter_id ?? "")) || {};
            setHit({ side: e.meta?.side || e.side, text: `Big hit${who.last ? ` · ${who.last}` : ""}`, key: e.seq });
            flash("hit", () => setHit(null), 1800);
          }
        } else if (type === "attempt") {
          const out = upper(e.outcome);
          if (out === "SAVED" || out === "GOAL") {
            const k = String(e.shooter_id ?? e.shooter_name ?? "");
            P.shots.set(k, (P.shots.get(k) || 0) + 1);
          }
          const ch = e.chance;
          if (e.shot_loc && (ch === "high_danger" || ch === "breakaway" || ch === "rebound" || e.rebound)) {
            const xgv = has(e.xg) ? num(e.xg) : 0;
            // "High-danger" only when the number backs it up; a low value next to a big label reads as a bug.
            const by = surnameOf(e.shooter_name) || "";
            const label = ch === "breakaway" ? (aloneAt(P.frames, e, rosterRef.current) ? "Breakaway · High danger" : "Rush chance") : ch === "rebound" || e.rebound ? "Rebound" : e.meta?.danger === "high" || xgv >= 0.15 || !xgv ? "High danger" : "Good chance";
            setDanger({ side: e.side, text: by ? `${label} · ${by}` : label, key: e.seq });
            rinkApi.current?.effect("chance");
            flash("danger", () => setDanger(null), 1700);
          }
          if (out === "SAVED" && num(e.importance) >= 3) {
            if (e._p - P.lastSaveReplay > 240 && speedRef.current <= 1 && replaysRef.current && !simToEndRef.current) {
              P.lastSaveReplay = e._p;
              P.pendingReplay = { kind: "save", at: e._p + 0.8, from: e._p - 2.2, to: e._p + 0.5, anchor: e._p };
            }
          }
          if ((out === "SAVED" || out === "GOAL") && (e.goalie_id || e.goalie_name)) {
            const gk0 = String(e.goalie_id ?? e.goalie_name);
            if (!P.gSaves) P.gSaves = new Map();
            if (!P.gShots) P.gShots = new Map();
            P.gShots.set(gk0, (P.gShots.get(gk0) || 0) + 1);
            if (out === "SAVED") P.gSaves.set(gk0, (P.gSaves.get(gk0) || 0) + 1);
          }
          // Live stat pop-ups (E10), at most every ~2.5 game minutes.
          if (P.gc - P.lastPopGc > 150) {
            const gSide = otherSide(e.side);
            const k = String(e.shooter_id ?? e.shooter_name ?? "");
            const n = P.shots.get(k) || 0;
            const gk = String(e.goalie_id ?? e.goalie_name ?? "");
            const gsv = (P.gSaves && P.gSaves.get(gk)) || 0;
            const gsa = (P.gShots && P.gShots.get(gk)) || 0;
            if (out === "SAVED" && gSide && e.goalie_name && gsv >= 5 && !P.joined) {
              const sv = gsa ? gsv / gsa : null;
              setStatPop({ key: e.seq, side: gSide, name: e.goalie_name, text: `${gsv} save${gsv === 1 ? "" : "s"}${sv != null && gsa >= 5 ? ` · ${fmtPct(sv)}` : ""} tonight` });
              P.lastPopGc = P.gc;
              flash("pop", () => setStatPop(null), 4200);
            } else if (n >= 3 && !P.joined && e.shooter_name && e.side) {
              setStatPop({ key: e.seq, side: e.side, name: e.shooter_name, text: `${n} shots on goal tonight` });
              P.lastPopGc = P.gc;
              flash("pop", () => setStatPop(null), 4200);
            }
          }
        } else if (type === "goal") {
          const sa = e.score_after;
          if (!quiet && e.side === mineRef.current) setTimeout(() => tapeRef.current(e), 1300);
          const k = String(e.shooter_id ?? e.shooter_name ?? "");
          P.shots.set(k, (P.shots.get(k) || 0) + 1);
          setDelayed(null);
          setStop(null); // nothing covers the word GOAL
          if (e.goalie_id || e.goalie_name) {
            const g = String(e.goalie_id ?? e.goalie_name);
            if (!P.gShots) P.gShots = new Map();
            P.gShots.set(g, (P.gShots.get(g) || 0) + 1); // the one that beat him counts too
          }
          setCelebration({ seq: e.seq, side: e.side, abbr: tm[e.side]?.abbr || "", score: sa && has(sa.home) ? `${tm.away?.abbr || "AWY"} ${sa.away} – ${sa.home} ${tm.home?.abbr || "HME"}` : "" });
          flash("celeb", () => setCelebration(null), 1500);
          const info = rosterRef.current.get(String(e.shooter_id)) || {};
          const seasonN = num(e.meta?.season_goals ?? info.season_goals ?? info.season?.g ?? info.season?.goals, NaN);
          setScorer({
            seq: e.seq,
            side: e.side,
            name: e.shooter_name || info.name || "Goal",
            number: has(e.shooter_number) ? e.shooter_number : info.number,
            assists: Array.isArray(e.assist_names) ? e.assist_names : [],
            season: Number.isFinite(seasonN) && seasonN > 0 ? `His ${ordinal(seasonN)} of the season` : "",
            player: facePlayer(e.shooter_id, { ...(e.meta?.scorer_headshot || {}), name: e.shooter_name || info.name, side: e.side }, rosterRef.current, serverRef.current?.teams),
          });
          flash("scorer", () => setScorer(null), 6500);
          setGoalPulse((n) => n + 1);
          if (e.meta?.cue && !quiet) {
            P.cue = e.meta.cue;
            rinkApi.current?.effect("detail", { act: [P.cue] });
          }
          if (e.side === "home") {
            setHornPulse((n) => n + 1);
            if (!quiet && speedRef.current <= 2) songRef.current(tm.home?.name || tm.home?.abbr);
          } else sfx("whistle");
          // At 4x and 8x the replay is shorter, but you still see the goal.
          if (!quiet && replaysRef.current && !simToEndRef.current) P.pendingReplay = { kind: "goal", at: e._p + 4.4, from: e._p - (speedRef.current >= 4 ? 3.2 : 6), to: e._p + 0.8, anchor: e._p };
        } else if (type === "period_end") {
          sfx("horn");
          const per = num(e.period, 1);
          setPeriodCard({ period: per });
          setDrawer(null);
        } else if (type === "period_start" && num(e.period) > 1) {
          setBanner(num(e.period) >= 5 ? "Shootout" : num(e.period) === 4 ? "Overtime" : `${periodName(e.period)} period`);
          flash("banner", () => setBanner(null), 2600);
          setPeriodCard(null);
          rinkApi.current?.flood();
          sfx("organ");
        } else if (type === "final") {
          sfx("horn");
        }
      }
    }
    if (ls.length) setLines((prev) => [...prev, ...ls].slice(-MAX_LINES));
    if (snap) setDisp((prev) => ({ ...(prev || {}), ...snap, _p: snapAt }));
  };

  /* ---------- the playback loop (rAF; refs only, React state only on change) ---------- */
  useEffect(() => {
    let raf = 0;
    let last = performance.now();
    const pos = new Map();
    const frameMap = (f) => {
      if (!f._m) {
        const m = new Map();
        (Array.isArray(f.p) ? f.p : []).forEach((r) => m.set(String(r[0]), r));
        f._m = m;
      }
      return f._m;
    };
    const turn = (a, b, k) => a + ((((b - a) % 360) + 540) % 360 - 180) * k;
    /** The track at presentation time t. Frames come ten a second and already obey the physics; the puck goes straight between them, the men curve. */
    const sample = (P, t) => {
      const fs = P.frames;
      const n = fs.length;
      if (!n) return null;
      let lo = 0;
      if (t >= fs[n - 1]._p) lo = n - 1;
      else if (t > fs[0]._p) {
        let hi = n - 1;
        while (hi - lo > 1) {
          const mid = (lo + hi) >> 1;
          if (fs[mid]._p <= t) lo = mid;
          else hi = mid;
        }
      }
      const a = fs[lo];
      const b = fs[lo + 1] || null;
      const span = b ? b._p - a._p : 0;
      const k = b && span > 0 ? Math.max(0, Math.min(1, (t - a._p) / span)) : 0;
      const am = frameMap(a);
      const bm = b ? frameMap(b) : null;
      // men skate in curves: the ends of each step are matched to the step before and the step after
      const zm = lo > 0 && b && a._p - fs[lo - 1]._p < 0.25 ? frameMap(fs[lo - 1]) : null;
      const cm = b && fs[lo + 2] && fs[lo + 2]._p - b._p < 0.25 ? frameMap(fs[lo + 2]) : null;
      const k2 = k * k;
      const k3 = k2 * k;
      const bend = (id, i, p, q) => {
        const z = zm && zm.get(id);
        const c = cm && cm.get(id);
        const m0 = z ? (q - num(z[i])) / 2 : q - p;
        const m1 = c ? (num(c[i]) - p) / 2 : q - p;
        return (2 * k3 - 3 * k2 + 1) * p + (k3 - 2 * k2 + k) * m0 + (3 * k2 - 2 * k3) * q + (k3 - k2) * m1;
      };
      const put = (id, x, y, f, pose) => {
        let out = P.posOut.get(id);
        if (!out) {
          out = [0, 0, 0, 0];
          P.posOut.set(id, out);
        }
        out[0] = x;
        out[1] = y;
        out[2] = f;
        out[3] = pose;
        pos.set(id, out);
      };
      pos.clear();
      am.forEach((r, id) => {
        const q = bm && bm.get(id);
        const near = k < 0.5 || !q ? r : q;
        if (q) put(id, bend(id, 1, num(r[1]), num(q[1])), bend(id, 2, num(r[2]), num(q[2])), turn(num(r[3]), num(q[3]), k), num(near[4], 1));
        else if (k < 0.5) put(id, num(r[1]), num(r[2]), num(r[3]), num(r[4], 1));
      });
      if (bm && k >= 0.5)
        bm.forEach((q, id) => {
          if (!pos.has(id)) put(id, num(q[1]), num(q[2]), num(q[3]), num(q[4], 1));
        });
      let pk = null;
      const pv = [0, 0];
      if (Array.isArray(a.pk)) {
        const ax = num(a.pk[0]);
        const ay = num(a.pk[1]);
        pk = [ax, ay];
        if (b && Array.isArray(b.pk) && span < 1.2) {
          const dx = num(b.pk[0]) - ax;
          const dy = num(b.pk[1]) - ay;
          pk = [ax + dx * k, ay + dy * k];
          pv[0] = dx / span;
          pv[1] = dy / span;
        }
      }
      const near = k < 0.5 || !b ? a : b;
      const gc = b && b._g >= a._g ? a._g + (b._g - a._g) * k : a._g;
      const pz = b ? num(a.pz) + (num(b.pz) - num(a.pz)) * k : num(a.pz);
      return { pos, pk, near, gc, pv, pz, pp: a.pp || null };
    };
    /** Play every sound and spark between the last picture and this one, each once. */
    const effects = (P, from, to, now) => {
      const fs = P.frames;
      const api = rinkApi.current;
      const fast = speedRef.current >= 4;
      const say = (kind, gap) => {
        if (now - (P.sound[kind] || 0) < gap) return;
        P.sound[kind] = now;
        sfxRef.current(kind);
      };
      let lo = 0;
      let hi = fs.length;
      while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (fs[mid]._p <= from) lo = mid + 1;
        else hi = mid;
      }
      for (; lo < fs.length && fs[lo]._p <= to; lo += 1) {
        const f = fs[lo];
        const m = frameMap(f);
        const pk = f.pk || [0, 0];
        if (Array.isArray(f.sp))
          f.sp.forEach((id) => {
            const q = m.get(String(id));
            if (!q) return;
            api?.effect("snow", { x: num(q[1]), y: num(q[2]) });
            if (!fast && !P.replay) say("skate", 380);
          });
        if (!Array.isArray(f.fx)) continue;
        for (const x of f.fx) {
          const [kind, who, more] = x;
          const q = m.get(String(who));
          const at = { x: q ? num(q[1]) : pk[0], y: q ? num(q[2]) : pk[1] };
          if (kind === "pass" || kind === "dump") {
            if (!fast) say("pass", 160);
          } else if (kind === "shot") {
            say("shot", 120);
            if (more === "one_timer") api?.effect("word", { text: "ONE-TIMER!", ...at });
            P.shotBy = rosterRef.current.get(String(who))?.side || null;
          } else if (kind === "save" || kind === "block") {
            api?.effect("save", { x: pk[0], y: pk[1] });
            if (!(kind === "save" && Math.abs(pk[0]) > 89)) api?.effect("word", { text: kind === "save" ? "SAVE" : "BLOCKED", x: pk[0], y: pk[1] });
            say("pad", 150);
            if (!P.replay && kind === "save") say(P.shotBy === "home" ? "ooh" : "relief", 2500);
          } else if (kind === "post" && num(f._p) - (P.missAt ?? -9) < 1.2 && num(f._p) >= P.missAt) {
            say("post", 200); // it already went wide: the frame rattles, nobody calls it a post
          } else if (kind === "post") {
            api?.effect("post", { x: pk[0], y: pk[1] });
            api?.effect("word", { text: "POST", x: pk[0], y: pk[1] });
            say("post", 200);
            if (!P.replay) say("ooh", 2500);
          } else if (kind === "flag") {
            if (!P.replay && who === "icing" && more === "race") {
              setTrick({ key: `w${f._p}`, side: null, text: `${serverRef.current?.teams?.[x[3]]?.abbr || ""} iced it · Race to the dots` });
              flash("trick", () => setTrick(null), 1600);
            } else if (!P.replay && who === "icing" && more === "won") {
              setTrick({ key: `w${f._p}`, side: null, text: `Icing on ${teams?.[x[3]]?.abbr || "them"} · Faceoff in their end` });
              flash("trick", () => setTrick(null), 1600);
            } else if (!P.replay && who === "icing" && more === "played") {
              setTrick({ key: `w${f._p}`, side: null, text: "Played before the line · No icing" });
              flash("trick", () => setTrick(null), 1500);
            } else if (!P.replay && more === "waved") {
              setTrick({ key: `w${f._p}`, side: null, text: "Beaten to the dots · Icing waved off" });
              flash("trick", () => setTrick(null), 1500);
            } else if (!P.replay && more === "clear") {
              setTrick({ key: `w${f._p}`, side: null, text: "Everybody is out · Play on" });
              flash("trick", () => setTrick(null), 1300);
            }
          } else if (kind === "sixth") {
            if (!P.replay) {
              setTrick({ key: `w${f._p}`, side: more, text: `${serverRef.current?.teams?.[more]?.abbr || "They"} have six skaters out!` });
              flash("trick", () => setTrick(null), 2200);
            }
          } else if (kind === "nocall") {
            const v = m.get(String(more));
            const spot = v ? { x: num(v[1]), y: num(v[2]) } : at;
            api?.effect("hit", spot);
            api?.effect("word", { text: `${CALL_WORD[x[3]] || "FOUL"}? NO CALL!`, call: "no", ...spot });
            if (x[4] !== "unseen" && x[4] !== "blocked") api?.effect("wash", {});
            if (!P.replay) say("groan", 2500);
          } else if (kind === "yell") {
            if (!P.replay) {
              api?.effect("yell", { side: who, text: YELLS[Math.floor(num(f._p) * 7) % YELLS.length] });
              say("yell", 1500);
            }
          } else if (kind === "thump") {
            api?.effect("snow", at);
            if (!fast) say("boards", 420);
          } else if (kind === "pad") {
            api?.effect("word", { text: "PLAYS THE REBOUND", ...at });
          } else if (kind === "gset") {
            if (!fast) say("pass", 160);
          } else if (kind === "wide" || kind === "over") {
            P.missAt = num(f._p);
            api?.effect("word", { text: kind === "over" || num(f.pz) > 4 ? "OVER" : "WIDE", x: pk[0], y: pk[1] });
            if (!fast) say("boards", 200);
            if (!P.replay && P.shotBy === "home") say("groan", 2500);
          } else if (kind === "foul") {
            const v = m.get(String(more));
            api?.effect("hit", v ? { x: num(v[1]), y: num(v[2]) } : at);
            api?.effect("word", { text: x[4] ? `${CALL_WORD[x[3]] || "PENALTY"}!` : `${CALL_WORD[x[3]] || "PENALTY"}!`, call: "yes", ...(v ? { x: num(v[1]), y: num(v[2]) } : at) });
            say("hit", 200);
            if (!P.replay) {
              if (!fast) P.freeze = now + 260; // a beat on it, so nobody misses what he did
              P.foul = { p: f._p, who: String(who) };
            }
          } else if (kind === "defl") {
            api?.effect("save", { x: pk[0], y: pk[1] });
            api?.effect("word", { text: "TIPPED!", ...at });
            say("tick", 120);
          } else if (kind === "play") {
            const side = rosterRef.current.get(String(who))?.side;
            if (side && !P.replay) {
              const page = String(more || "");
              setPlayOn({ side, name: page.replace("\u2605 ", ""), mine: page.startsWith("\u2605") });
              flash("playon", () => setPlayOn(null), 3600);
            }
          } else if (kind === "keep") {
            api?.effect("word", { text: `${num(more)} PASSES. THEY ARE PINNED`, ...at });
            if (!P.replay && !fast && rosterRef.current.get(String(who))?.side === "home") say("ooh", 4000);
          } else if (kind === "deke") {
            if (!fast && now - (P.sound.deke || 0) > 3500) {
              P.sound.deke = now;
              api?.effect("snow", at);
              api?.effect("word", { text: "DEKE!", ...at });
              say("skate", 200);
            }
          } else if (kind === "gstop") {
            // on its way past the post, and he takes it anyway: a stop, never a block
            api?.effect("save", { x: pk[0], y: pk[1] });
            api?.effect("word", { text: "STOPPED", x: pk[0], y: pk[1] });
            say("pad", 150);
            if (!P.replay) say(P.shotBy === "home" ? "ooh" : "relief", 2500);
          } else if (kind === "gloves") {
            const w = rosterRef.current.get(String(who));
            api?.effect("gear", { ...at, side: w?.side || "home" });
            say("tick", 120);
            if (!P.replay) say("swell", 2500);
          } else if (kind === "punch") {
            const v = m.get(String(more));
            const spot = v ? { x: num(v[1]), y: num(v[2]) } : at;
            if (x[3]) {
              api?.effect("punch", { ...spot });
              say("hit", 130);
              if (!P.replay && P.head - num(P.roarAt, -9) > 3) {
                P.roarAt = P.head;
                sfxRef.current("ooh");
              }
            }
          } else if (kind === "takedown") {
            const v = m.get(String(more));
            api?.effect("punch", { ...(v ? { x: num(v[1]), y: num(v[2]) } : at), big: 1 });
            say("boards", 200);
            if (!P.replay) say("swell", 1500);
          } else if (kind === "off_bench") {
            const w = rosterRef.current.get(String(who));
            api?.effect("chance", {});
            if (!P.replay) {
              if (P.stopInfo?.reason === "fight") {
                P.stopInfo = { ...P.stopInfo, benchMan: w?.last || w?.name || "A player", key: `ob${f._p}`, p: f._p };
                setStop(P.stopInfo);
              }
              sfxRef.current("swell");
            }
          } else if (kind === "brawl" || kind === "goalie_fight") {
            api?.effect("chance", {});
            if (!P.replay) {
              if (kind === "brawl" && P.stopInfo?.reason === "fight") {
                P.stopInfo = { ...P.stopInfo, brawl: true, key: `br${f._p}`, p: f._p };
                setStop(P.stopInfo);
              }
              setTrick({ key: `b${f._p}`, side: null, text: kind === "brawl" ? "LINE BRAWL" : "GOALIE FIGHT" });
              flash("trick", () => setTrick(null), 3200);
              sfxRef.current("swell");
            }
          } else if (kind === "battle2") {
            say("boards", 300);
          } else if (kind === "ref_way") {
            api?.effect("refway", at);
            api?.effect("word", { text: "HITS THE REF!", ...at });
            say("boards", 200);
          } else if (kind === "bounce" || kind === "knuckle" || kind === "fumble") {
            // the puck itself shows it; only a lost puck is worth a word, and not often
            if (!fast && kind === "fumble" && now - (P.sound.word || 0) > 20000) {
              P.sound.word = now;
              api?.effect("word", { text: "LOSES IT", ...at });
            }
          } else if (kind === "goal") {
            const side = rosterRef.current.get(String(who))?.side || null;
            api?.effect("goal", { end: pk[0] >= 0 ? 1 : -1, side });
            if (!P.replay && !fast) P.freeze = now + 450; // hold the picture for a beat
          } else if (kind === "board") {
            if (!fast) say("boards", 300);
          } else if (kind === "hit" || kind === "bighit") {
            const v = m.get(String(more));
            const spot = v ? { x: (at.x + num(v[1])) / 2, y: (at.y + num(v[2])) / 2 } : at;
            api?.effect(kind === "bighit" ? "glass" : "hit", spot);
            say(kind, 200);
            if (!P.replay && kind === "bighit") {
              P.freeze = now + 90;
              if (rosterRef.current.get(String(who))?.side === "home") say("cheer", 3000);
            }
          } else if ((kind === "poke" || kind === "tip") && !fast) {
            say("tick", 200);
            if (kind === "tip" && now - (P.sound.word || 0) > 2500) {
              P.sound.word = now;
              api?.effect("save", { x: pk[0], y: pk[1] });
              api?.effect("word", { text: "PICKED OFF", x: pk[0], y: pk[1] });
            }
          }
        }
      }
    };

    const loop = (now) => {
      const dt = Math.min(0.1, Math.max(0, (now - last) / 1000));
      last = now;
      const P = pb.current;
      if (P.ready) {
        // Instant replay (E1/E2): the live head waits while a replay head re-runs the buffered frames in slow motion.
        if (!P.replay && P.pendingReplay && P.head >= P.pendingReplay.at) {
          const R = P.pendingReplay;
          P.pendingReplay = null;
          if (replaysRef.current && !simToEndRef.current && P.frames.length && P.frames[0]._p <= R.from + 0.5) {
            P.replay = { ...R, t: R.from };
            P.fxAt = R.from;
            rinkApi.current?.cut();
            setReplay({ kind: R.kind });
            // Bring the analyst's breakdown forward so it plays over the replay.
            const pull = [];
            const horizon = R.anchor + (R.kind === "goal" ? 16 : 9);
            P.pendLines = P.pendLines.filter((l) => {
              if (l.speaker === "color" && l._t <= horizon) {
                pull.push({ ...l, _at: Date.now() });
                return false;
              }
              return true;
            });
            if (pull.length) setLines((prev) => [...prev, ...pull].slice(-MAX_LINES));
          }
        }
        let viewT;
        const R = P.replay;
        if (R) {
          if (simToEndRef.current) R.skip = true;
          if (R.kind === "tape") {
            const was = R.run;
            runTape(R, dt);
            if (was && !R.run) setTapeLook((l) => ({ ...l, run: false }));
          } else R.t += dt * REPLAY_RATE;
          P.vel = 0;
          viewT = R.t;
          if ((R.t >= R.to && R.kind !== "tape") || R.skip) {
            P.replay = null;
            P.fxAt = P.head;
            rinkApi.current?.cut();
            // They threw it during the replay, so it lies there when the picture comes back live.
            if (P.cue) rinkApi.current?.effect("detail", { act: [P.cue], lying: true });
            P.cue = null;
            setReplay(null);
            viewT = P.head;
          }
        }
        let room = P.bufferedTo - P.head;
        const target = heldRef.current || introRef.current || P.replay || P.look ? 0 : speedRef.current;
        const frozen = now < P.freeze;
        // What may be left out: the rest of a whistle once it has been explained, and quiet spells that begin in neutral ice at
        // even strength. Never anything in an attacking zone or on a power play, and never the end of a close game.
        if (!P.replay && !P.pendingReplay && !frozen && target > 0 && watchRef.current !== "full" && now - P.jumpAt > 700 && P.frames.length) {
          while (P.marks.length && P.marks[0]._p < P.head - 80) P.marks.shift();
          const more = canFetchRef.current;
          let to = null;
          let left = 0;
          P.wantMore = false;
          if (P.ph === "fight") {
            /* nobody skips a fight */
          } else if (STOP_PHASES.has(P.ph) && P.ph !== "intermission") {
            const hold = P.ph === "goal" ? 6 : P.lastStopReason === "penalty" || P.lastStopReason === "fight" ? 5 : 3.2;
            if (P.head - num(P.stopAt, P.head) > hold) to = trimStop(P.frames, P.head);
            if (to !== null && to - P.head < 1.5) to = null;
          } else if (P.ph === "play" && P.zone === "nz" && P.mp === "EV" && !(P.gc >= 3480 && Math.abs(leadRef.current) <= 1) && P.gc < 3600) {
            const j = nextJump(P.marks, P.head, more ? P.bufferedTo : P.bufferedTo + 10, watchRef.current);
            P.wantMore = !!j?.open && more;
            if (j && (!P.wantMore || P.bufferedTo - P.head > 90)) {
              to = calmBefore(P.frames, Math.min(P.bufferedTo, j.to));
              if (to - P.head < 10) to = null;
              else left = to - P.head;
            }
          }
          if (to !== null) {
            const was = P.gc;
            P.head = Math.min(P.bufferedTo, to);
            P.jumpAt = now;
            P.wantMore = false;
            P.fxAt = P.head;
            revealRef.current(P.head, true);
            const sm = sample(P, P.head);
            const c = clockFromT(sm ? sm.gc : was);
            if (left) {
              setWipe({ key: P.head, text: `${Math.max(1, Math.round((sm ? sm.gc : was) - was))} seconds later · ${periodName(c.period)} ${mmss(c.left)}` });
              flash("wipe", () => setWipe(null), 900);
            }
            setStop(null);
            setDelayed(null);
            setArm(null);
            P.armUp = "";
            rinkApi.current?.cut();
            room = P.bufferedTo - P.head;
          }
        } else if (watchRef.current === "full") P.wantMore = false;
        // The horn has gone: a few seconds of everybody leaving the ice, then the intermission card. Not a minute of empty ice.
        if (P.ph !== "intermission") P.breakAt = 0;
        else if (target > 0 && !P.replay && !P.pendingReplay && intRef.current) {
          if (!P.breakAt) P.breakAt = P.head;
          if (P.head - P.breakAt > 6 && P.bufferedTo - P.head > 0.3) {
            P.head = P.bufferedTo;
            P.fxAt = P.head;
            revealRef.current(P.head, true);
            room = 0;
          }
        }
        // The break is over: straight to the skaters lining up, not a minute of empty ice.
        if (target > 0 && !P.replay && P.ph === "intermission" && !intRef.current) {
          const nx = P.frames.find((f) => f._p > P.head && f.ph !== "intermission");
          const last = P.frames[P.frames.length - 1];
          const go = nx ? nx._p : last && last._p > P.head ? last._p : P.head;
          if (go - P.head > 1) {
            P.head = Math.min(P.bufferedTo, go);
            P.fxAt = P.head;
            revealRef.current(P.head, true);
            rinkApi.current?.cut();
            room = P.bufferedTo - P.head;
          }
        }
        if (!P.replay && !frozen) {
          const ease = Math.max(0, Math.min(1, room / 1.5));
          P.vel += (target * ease - P.vel) * Math.min(1, dt * 5);
          if (room <= 1e-4) P.vel = 0;
          P.head = Math.min(P.bufferedTo, P.head + Math.max(0, P.vel) * dt);
          room = P.bufferedTo - P.head;
          viewT = P.head;
          revealRef.current(P.head);
        } else if (!P.replay) viewT = P.head;
        if (viewT > P.fxAt) {
          effects(P, P.fxAt, viewT, now);
          P.fxAt = viewT;
        }

        const smp = sample(P, viewT);
        if (smp) {
          const { near } = smp;
          const pk = smp.pk;
          const ph = near.ph || "play";
          if (!P.replay) P.gc = smp.gc;
          else P.replay.gc = smp.gc;
          const cam = P.replay?.kind === "tape" ? P.replay.cam : null; // the camera you picked for the replay
          const c0 = has(near.c) ? String(near.c) : null;
          if (pk) P.pk = pk;
          // the face changes once he has had it for a moment, so quick touches do not flicker
          if (!P.replay && c0 !== P.faceId) {
            if (c0 !== P.faceNext) [P.faceNext, P.faceAt] = [c0, now];
            else if (c0 && now - P.faceAt > 120) setOnPuck((P.faceId = c0));
          }
          // nobody has it: the card says so instead of naming the last man as if he still did
          if (c0 || P.replay) P.looseAt = now;
          const free = now - (P.looseAt || now) > 600;
          if (free !== !!P.looseUp) setPuckLoose((P.looseUp = free));
          const shot = !c0 && SHOT_TYPES.has(String(smp.pp || ""));
          const lv = Array.isArray(near.lv) ? near.lv.map(String) : [];
          let sig = `${rosterRef.current.size}:`;
          smp.pos.forEach((_, id) => {
            if (!lv.includes(id)) sig += `${id},`;
          });
          if (sig !== P.sig) {
            P.sig = sig;
            setOnIce([...smp.pos.keys()].filter((id) => !lv.includes(id)).sort().map((id) => ({ id, side: rosterRef.current.get(id)?.side || "home" })));
          }
          const loose = Math.hypot(smp.pv[0], smp.pv[1]);
          // the building gets louder the longer the home team keeps it in the other end
          if (ph !== "play" || near.z !== "a" || P.replay) P.camped = P.head;
          else if (P.head - num(P.camped, P.head) > 7 && speedRef.current < 4) {
            P.camped = P.head - 2;
            sfxRef.current("swell");
          }
          rinkApi.current?.draw({
            pos: smp.pos,
            pk,
            pz: smp.pz,
            pv: smp.pv,
            carrier: c0,
            box: Array.isArray(near.bx) ? near.bx.map((r) => [String(r[0]), num(r[1]), num(r[2])]) : [],
            quiet: ph !== "play",
            flying: c0 || !pk ? null : shot ? "shot" : loose > 24 ? "pass" : null,
            dot: ph === "faceoff" ? near.fo?.dot || P.foDot : null,
            signal: near.dp ? { kind: "delayed" } : near.dl ? { kind: `dl_${near.dl[0]}` } : ph === "goal" ? { kind: "goal" } : STOP_PHASES.has(ph) && P.head - P.lastStopPt < 9 ? { kind: P.lastStopReason, what: P.lastCall } : null,
            close: !!P.replay && !cam,
            view: cam ? (cam === "tv" ? "tv" : "ice") : P.replay && P.replay.kind === "goal" ? "ice" : null,
            stand: cam === "net" && pk ? netCam(P.replay, pk) : undefined,
            mark: P.replay && P.replay.kind === "penalty" ? P.replay.who : null,
            fight: Array.isArray(near.ft) ? near.ft : null,
            tidy: ph === "faceoff" || ph === "play",
            look: near.ft?.length ? [0, 1].map((j) => (near.ft[0][j] * 2 + near.ft.reduce((a, r) => a + r[j], 0)) / (near.ft.length + 2)) : P.replay && P.replay.kind === "penalty" && smp.pos.get(P.replay.who) ? smp.pos.get(P.replay.who) : null,
            speed: P.replay ? 1 : speedRef.current,
          });

          // a ruling that came in as the puck was dropped does not sit over live play
          if (ph === "play" && P.stopInfo && P.stopInfo.p > 0 && P.head - P.stopInfo.p > 3.5) {
            P.stopInfo.p = -99;
            setStop(null);
          }
          if (!P.replay) {
            // shift clocks (game seconds since each player stepped on)
            let lsig = "";
            smp.pos.forEach((_, id) => {
              lsig += `${id},`;
            });
            if (lsig !== P.liveSig) {
              P.liveSig = lsig;
              smp.pos.forEach((_, id) => {
                if (!P.shiftStart.has(id)) P.shiftStart.set(id, P.gc);
              });
              [...P.shiftStart.keys()].forEach((id) => {
                if (!smp.pos.has(id)) P.shiftStart.delete(id);
              });
            }
            const sfx = sfxRef.current;
            // Who is short, and whose net is empty, straight from the picture.
            let mpNow = String(near.mp || "EV");
            // a linesman's arm stays on the screen for exactly as long as it is up
            const armNow = near.dl ? `${near.dl[0]}|${near.dl[1]}` : "";
            if (armNow !== (P.armUp || "")) {
              P.armUp = armNow;
              if (armNow) setArm({ kind: near.dl[0], side: near.dl[1] });
              else setArm(null);
            }
            const shNow = near.sh ? `${near.sh.home}|${near.sh.away}` : "";
            if (shNow !== (P.shapeSig || "")) {
              P.shapeSig = shNow;
              setShapes(near.sh || null);
            }
            if (ph === "play" && smp.pos.size >= 6) {
              const g = { home: false, away: false };
              smp.pos.forEach((_, id) => {
                const who = rosterRef.current.get(id);
                if (who && upper(who.pos || who.position) === "G") g[who.side] = true;
              });
              const open = !g.home && g.away ? "home" : !g.away && g.home ? "away" : null;
              if (open) mpNow = `EN:${open}`;
            } else if (P.mp.startsWith("EN:") && !mpNow.startsWith("PP:")) mpNow = P.mp;
            if (mpNow !== P.mp) {
              P.mp = mpNow;
              setStrength(mpNow);
            }
            // possession zone for the situation line
            let zone = null;
            const posSide = near.pos || null;
            if (posSide && pk) {
              const per = clockFromT(P.gc).period;
              const attacksRight = (posSide === "home") === homeAttacksRight(per);
              zone = Math.abs(pk[0]) <= 25 ? "nz" : (pk[0] > 25) === attacksRight ? "oz" : "dz";
            }
            if (ph !== P.ph || posSide !== P.pos || zone !== P.zone) {
              const wasStop = STOP_PHASES.has(P.ph);
              const isStop = STOP_PHASES.has(ph) && ph !== "intermission";
              if (isStop && !wasStop) P.stopAt = P.head;
              if (isStop && !wasStop && ph !== "goal") {
                let reason = ph !== "stoppage" ? ph : P.head - P.lastStopPt < 6 && P.lastStopReason ? P.lastStopReason : "whistle";
                if (reason === "whistle" && (P.gc < 1 || P.gc % 1200 < 1)) reason = "opening";
                P.stopAt = P.head;
                setStop(P.stopInfo && P.head - P.stopInfo.p < 6 ? P.stopInfo : { reason, key: `${Math.round(P.head * 10)}` });
                if (ph !== "goal") {
                  sfx("whistle");
                  P.stopCount += 1;
                  if (P.stopCount % 3 === 0) flash("organ", () => sfxRef.current("organ"), 1300);
                }
              } else if (!isStop && wasStop) {
                setStop(null);
                if (P.stopInfo) P.stopInfo.p = -99;
              }
              P.ph = ph;
              P.pos = posSide;
              P.zone = zone;
              setPhase({ ph, pos: posSide, zone });
            }
          }
          // keep a minute and a half of frames behind the head for replays
          if (P.frames.length > 500 && P.frames[200]._p < P.head - TAPE_BACK - 5 && !P.replay && !P.pendingReplay) P.frames.splice(0, 200);
        } else if (!P.replay) {
          P.gc = P.head; // no tracking at all: game clock follows the head
        }

        const sec = Math.floor(P.gc);
        if (sec !== P.shownSec) {
          P.shownSec = sec;
          setGameSec(P.gc);
        }
        const ptS = Math.floor(P.head);
        if (ptS !== P.shownPt) {
          P.shownPt = ptS;
          setHeadPt(P.head);
        }

        // Safety net: nothing more will be fetched (intermission, final) but events are still queued past the buffer.
        if (!canFetchRef.current && !heldRef.current && P.pendEvents.length && P.head >= P.bufferedTo - 0.25) {
          P.bufferedTo = Math.max(P.bufferedTo, P.pendEvents[P.pendEvents.length - 1]._p + 0.3);
        }
        // Nothing to show between here and the next picture (a skipped stretch): go straight there instead of waiting.
        if (!P.replay && P.frames.length && P.frames[P.frames.length - 1]._p < P.head - 1 && P.bufferedTo > P.head + 5) P.bufferedTo = P.head;
        const needMore = P.wantMore || simToEndRef.current || P.bufferedTo - P.head < bufferMin(speedRef.current, watchRef.current);
        if (needMore && canFetchRef.current && !P.fetching && now - P.lastFetch > FETCH_GAP_MS && now > P.backoffUntil) fetchRef.current();
        const isBuf = !heldRef.current && !introRef.current && !P.replay && !P.look && canFetchRef.current && room < 1 && P.vel < target * 0.5;
        if (isBuf !== P.buffering) {
          P.buffering = isBuf;
          setBuffering(isBuf);
        }
      }
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, [flash]);

  const skipReplay = useCallback(() => {
    const R = pb.current.replay;
    if (R) R.skip = true;
  }, []);

  /* ---------- instant replay: the game waits while you look at the last minute and a half again ---------- */
  const tapeOn = replay?.kind === "tape";
  const taped = pb.current.frames.length > 0 && pb.current.head - pb.current.frames[0]._p > 2; // after a reload the tape starts empty
  const tapeNow = useCallback(() => (pb.current.replay?.kind === "tape" ? pb.current.replay : null), []);
  const startTape = () => {
    const P = pb.current;
    if (!P.ready || simToEnd) return;
    const nameOf = (id) => rosterRef.current.get(String(id ?? ""))?.name;
    const R = openTape(P.frames, P.head, events, nameOf);
    if (!R) return;
    R.cam = tapeLook.cam;
    P.replay = R;
    P.fxAt = R.t;
    rinkApi.current?.cut();
    booth.hush();
    setDrawer(null);
    setHelp(false);
    setStatsOpen(false);
    setSoundMenu(false);
    setLogOpen(false);
    setTapeLook({ run: true, rate: R.rate, cam: R.cam });
    setReplay({ kind: "tape" });
  };
  const tapeSet = (o) => {
    const R = tapeNow();
    if (!R) return;
    Object.assign(R, o);
    setTapeLook((l) => ({ ...l, ...o }));
  };
  const tapeGo = (t, run) => {
    const R = tapeNow();
    if (!R) return;
    const to = Math.max(R.from, Math.min(R.to, t));
    if (Math.abs(to - R.t) > 1.5) rinkApi.current?.cut();
    R.t = to;
    pb.current.fxAt = to;
    tapeSet({ run });
  };
  const tapeClock = useCallback((gc) => {
    const c = clockFromT(gc);
    return `${periodName(c.period)} ${mmss(c.left)}`;
  }, []);
  const tapeCtl = {
    seek: (t, run = false) => tapeGo(t, run),
    jump: (t) => tapeGo(t, true),
    step: (n) => tapeGo((tapeNow()?.t ?? 0) + n * 0.1, false),
    toggle: () => {
      const R = tapeNow();
      if (!R) return;
      if (!R.run && R.t >= R.to - 0.05) tapeGo(R.to - 8, true);
      else tapeSet({ run: !R.run });
    },
    rate: (rate) => tapeSet({ rate }),
    cam: (cam) => {
      tapeSet({ cam });
      rinkApi.current?.cut();
    },
    close: skipReplay,
  };

  /* ---------- derived display ---------- */
  const view = useMemo(() => disp || server || {}, [disp, server]);
  const teams = useMemo(() => server?.teams || disp?.teams || {}, [server, disp]);
  const colors = useMemo(() => kitColors(teams), [teams]);
  colorsRef.current = colors;

  const roster = useMemo(() => {
    const m = rosterRef.current;
    const put = (p, side) => {
      if (!p || !has(p.player_id)) return;
      const k = String(p.player_id);
      m.set(k, { ...(m.get(k) || {}), ...p, ...(p.skin_tone ? { skin: p.skin_tone } : {}), side: side || p.side || m.get(k)?.side });
    };
    const r = server?.roster;
    if (r && typeof r === "object") Object.entries(r).forEach(([id, p]) => put({ ...p, player_id: id }, p?.side));
    const oi = view.on_ice || {};
    (oi.home || []).forEach((p) => put(p, "home"));
    (oi.away || []).forEach((p) => put(p, "away"));
    put(oi.home_goalie, "home");
    put(oi.away_goalie, "away");
    (view.bench?.players || []).forEach((p) => put(p, view.bench?.user_side));
    return new Map(m);
  }, [server, view]);

  const liveScore = useMemo(() => {
    let evT = null;
    for (let i = events.length - 1; i >= 0; i -= 1)
      if (["goal", "review", "final"].includes(events[i]?.type) && events[i].score_after && has(events[i].score_after.home)) {
        evT = events[i];
        break;
      }
    // The last goal shown is the score. A snapshot can be older than the goal it arrives after, so it may only add to it.
    const a = evT?.score_after;
    const b = view.score;
    if (!a || !b) return a || b || {};
    return num(b.home) + num(b.away) > num(a.home) + num(a.away) && num(view.seq) > num(evT.seq) ? b : a;
  }, [events, view]);
  // The board waits for the ruling: from the challenge until the officials have spoken it shows the score with the goal in it.
  const board = useRef({ last: liveScore, kept: null, at: 0 });
  const looking = ruling?.reason === "underreview";
  if (looking && !board.current.kept) Object.assign(board.current, { kept: board.current.last, at: Date.now() });
  else if (board.current.kept && ((ruling && !looking) || Date.now() - board.current.at > 15000)) board.current.kept = null;
  const score = board.current.kept || liveScore;
  board.current.last = score;

  const otLen = useMemo(() => {
    const c = server?.clock;
    if (c && num(c.period) === 4 && has(c.sec_left_period)) return Math.max(60, num(c.sec_elapsed_game) - 3600 + num(c.sec_left_period));
    return 300;
  }, [server]);
  const playbackDone = pb.current.head >= pb.current.bufferedTo - 0.25 && pb.current.pendEvents.length === 0 && !replay;
  const isFinal = serverFinal && playbackDone;
  const hold = server?.coach?.hold || null;                // the game is waiting for an answer from the bench
  const isPausedView = held || (serverPaused && playbackDone);
  const intermission = !!view.clock?.intermission || (serverInt && playbackDone);
  // A horn after the third with a winner on the board ends the game: no break, no overtime card.
  const decided = num(periodCard?.period) >= 3 && num(score.home) !== num(score.away);
  const shootout = !isFinal && (num(view.clock?.period) >= 5 || phase.ph === "shootout");
  // After the horn the clock reads 0:00 of the period just played, not 20:00 of the next.
  const hc = phase.ph === "intermission" && gameSec >= 1199 ? { ...clockFromT(gameSec - 2, otLen), left: 0 } : gameSec >= 3600 && gameSec < 3601 && num(score.home) !== num(score.away) ? { period: 3, left: 0 } : clockFromT(gameSec, otLen);
  const period = shootout ? 5 : hc.period;
  const clockText = shootout ? "SO" : intermission ? mmss(view.clock?.sec_left_period ?? 0) : mmss(hc.left);
  // Strength comes from the picture itself, so it can never be a chunk late.
  const manpower = useMemo(() => {
    const m = /^(PP|EN):(home|away)$/.exec(strength);
    if (m && m[1] === "EN") return { state: "EN", en_side: m[2], pp_side: null };
    if (m) {
      const running = (list) => (list || []).filter((p) => p.side === otherSide(m[2]) && (p.gone ?? p.end) > gameSec).map((p) => Math.min(p.len || 9999, p.end - gameSec));
      let down = running(pb.current.pens);
      if (!down.length) down = running(view.manpower?.pens); // the page was opened in the middle of it
      const left = down.length ? Math.min(...down) : null;
      return { state: "PP", pp_side: m[2], pp_sec_left: left, text: down.length > 1 ? "5 on 3" : "PP" };
    }
    return { state: upper(strength) || "EV", pp_side: null };
  }, [strength, gameSec, view.manpower]);
  const mpState = manpower.state;
  const ppLeft = manpower.pp_side && has(manpower.pp_sec_left) ? mmss(manpower.pp_sec_left) : null;
  useEffect(() => {
    rinkApi.current?.power(ppLeft ? { time: ppLeft, word: manpower.text === "5 on 3" ? "5 ON 3" : "POWER PLAY" } : null);
  }, [ppLeft, manpower.text]);
  const coach = useMemo(() => server?.coach || {}, [server]);
  const userSide = server?.bench?.user_side || (teams.home?.is_user ? "home" : teams.away?.is_user ? "away" : null);
  mineRef.current = userSide;
  const stopped = STOP_PHASES.has(phase.ph) || phase.ph === "faceoff";

  // Drama: one state at a time, strongest first (E7).
  const diff = num(score.home) - num(score.away);
  let drama = null;
  let dramaText = "";
  if (!isFinal && !intermission) {
    if (shootout) {
      drama = "so";
      dramaText = "Shootout";
    } else if (mpState === "EN") {
      const enOf = manpower.en_side;
      drama = enOf ? `en-${enOf}` : "en";
      dramaText = `Empty net${enOf ? ` · ${teams?.[enOf]?.abbr || ""} goalie pulled` : ""}`;
    } else if (manpower.pp_side && (mpState === "PP" || mpState === "SH")) {
      drama = `pp-${manpower.pp_side}`;
      dramaText = "";
    } else if (period === 4) {
      drama = "ot";
      dramaText = `Overtime${mpState === "3V3" ? " · 3 on 3" : ""}`;
    } else if (period === 3 && hc.left <= 120 && Math.abs(diff) <= 1) {
      drama = "late";
      dramaText = diff === 0 ? "Final minutes · tied" : "Final minutes · one-goal game";
    }
  }
  leadRef.current = diff;
  const late = drama === "late" || drama === "ot";

  // Situation line from the frame at the head (A25), the server's sentence only while it's fresh.
  const context = useMemo(() => {
    const line = server?.series ? seriesLine(server.series, teams) : "";
    if (line) {
      const [top, ...rest] = line.split(". ");
      return { top, line: rest.join(". ") || `${teams?.away?.abbr || ""} at ${teams?.home?.abbr || ""}` };
    }
    const rec = (t) => (t?.record ? `${t.abbr} ${t.record}` : t?.abbr || "");
    return { top: server?.crowd?.rivalry?.name || (server?.honour_night || [])[0] || "Regular season", line: [rec(teams?.away), rec(teams?.home)].filter(Boolean).join("  ·  ") };
  }, [server?.series, server?.crowd?.rivalry?.name, server?.honour_night, teams]);

  const languages = Array.isArray(server?.languages) && server.languages.length ? server.languages : FALLBACK_LANGS;
  const langLabel = (languages.find((l) => l.code === lang) || FALLBACK_LANGS.find((l) => l.code === lang) || { label: lang }).label;

  /* ---------- audio ---------- */
  const ai=useAiBooth({enabled:soundOn && prefs.voice && aiVoice,sessionId,events,teams,score,volume:prefs.voiceVolume,lang,paused:isPausedView || tapeOn,speed});
  const keepRef = useRef(null);
  keepRef.current = (line) => {
    const P = pb.current;
    return stillTrue(line, { head: P.head, speed: speedRef.current, dead: STOP_PHASES.has(P.ph) || P.ph === "faceoff", onIce: new Set(onIce.map((p) => p.id)), names: [...rosterRef.current].map(([id, p]) => [id, p.last]) });
  };
  const booth = useBooth({ enabled: soundOn && prefs.voice && !aiVoice, volume: prefs.voiceVolume, lang, lines, clipsRef, keepRef, neural: ttsStatus?.worker === "up" });
  const crowdAudio = useCrowdAudio({
    enabled: soundOn && prefs.crowd,
    level: Math.min(1, num(view.crowd?.level, 0.3) + (late ? 0.15 : 0)) * (replay ? 0.6 : 1),
    mood: view.crowd?.mood,
    duck: aiVoice ? ai.speaking : booth.speaking,
    goalPulse,
    hornPulse,
    volume: prefs.volume,
  });
  sfxRef.current = crowdAudio.sfx;
  hushRef.current = booth.hush;
  songRef.current = crowdAudio.song;
  const updatePrefs = (patch) =>
    setPrefs((p) => {
      const next = { ...p, ...patch };
      writeSoundPrefs(next);
      return next;
    });
  const [heard, setHeard] = useState("");
  /** Plays the last line again on its own, so it is clear whether the voice reaches the speakers. */
  const hearVoice = () => {
    const rec = [...clipsRef.current.values()].reverse().find((r) => r.url);
    if (!rec) {
      setHeard("No line is ready yet. Let the game run a few seconds.");
      return;
    }
    const a = new Audio(rec.url);
    a.volume = clampN(num(prefs.voiceVolume, 1), 0, 1);
    a.play().then(
      () => setHeard("Playing now. If you hear nothing, turn up Windows."),
      () => setHeard("The browser blocked the sound. Click the page and try again.")
    );
  };
  const turnSoundOn = () => {
    crowdAudio.unlock();
    if (!aiVoice) booth.prime();
    setSoundOn(true);
  };
  const hearOn = () => {
    updatePrefs({ voice: true });
    if (!soundOn) turnSoundOn();
  };
  const toggleSound = () => {
    writeText(MUTED_KEY, soundOn ? "yes" : "no");
    if (soundOn) setSoundOn(false);
    else turnSoundOn();
  };
  const pickLang = (code) => {
    setLang(code);
    writeLang(code);
  };
  const neural = ttsStatus && ttsStatus.worker === "up" && ttsStatus.engine && ttsStatus.engine !== "browser";
  const voiceLabel = !soundOn
    ? null
    : !prefs.voice
    ? "Commentary off"
    : aiVoice ? (ai.ready ? "AI on air" : ai.status==="Connecting AI…" ? ai.status : "AI offline · captions")
    : neural
    ? "Commentary on"
    : booth.status === "unsupported"
    ? "No speech engine · captions"
    : booth.status === "novoice"
    ? `No ${langLabel} voice · captions`
    : "Commentary on";

  // Caption: what the booth is saying; the last line stays (dimmed) so the strip never jumps.
  const [, forceTick] = useState(0);
  useEffect(() => {
    const id = setInterval(() => forceTick((n) => n + 1), 1000);
    return () => clearInterval(id);
  }, []);
  const lastLine = lines[lines.length - 1];
  const captionLine = aiVoice && ai.ready && ai.caption ? ai.caption : booth.current || lastLine || null;
  const captionLive = aiVoice && ai.ready ? ai.speaking : !!booth.current || (lastLine && Date.now() - num(lastLine._at) < STALE_MS);

  // Chant (context-aware): shown for a few seconds when it changes, never during a replay.
  const [chant, setChant] = useState(null);
  const chantSrc = view.crowd?.chant || null;
  useEffect(() => {
    if (!chantSrc || !chantFits(chantSrc, diff)) return;
    setChant(chantSrc);
    const away = view.crowd?.chant_side === "away";
    if (lang === "en" && !replay && speed <= 4) crowdAudio.sing(chantSrc, { side: away ? "away" : "home", times: 4, key: view.crowd?.chant_key || null, loud: away ? 0.16 + 0.5 * num(view.crowd?.away_share) : 0.24 + 0.3 * num(view.crowd?.level, 0.4) });
    rinkApi.current?.effect("chant", { side: away ? "away" : "home" });
    flash("chant", () => setChant(null), 8500);
  }, [chantSrc, view.crowd?.chant_n]); // eslint-disable-line react-hooks/exhaustive-deps

  // The home fans' own habit: phones up, towels, or something on the ice. One for a goal comes with the goal.
  useEffect(() => {
    if (view.crowd?.cue?.act) rinkApi.current?.effect("detail", { act: [view.crowd.cue.act] });
  }, [view.crowd?.cue?.n]); // eslint-disable-line react-hooks/exhaustive-deps

  /* ---------- coach ---------- */
  const sendCoach = useCallback(
    async (kind, payload = {}) => {
      try {
        const r = await liveCoach(sessionId, { kind, payload });
        const order = r?.order || r || {};
        if (r?.snapshot) mergeServer({ coach: r.snapshot.coach, bench: r.snapshot.bench || serverRef.current?.bench, gc: r.snapshot.gc ?? serverRef.current?.gc });
        else if (r?.coach) mergeServer({ coach: r.coach });
        setLastOrder({ id: order.id, kind, payload, status: order.status || r?.status || "queued", reason: order.reason || "", effect: order.effect || "", key: Date.now() });
      } catch (e) {
        setLastOrder({ kind, payload, status: "rejected", reason: errMsg(e, "Order failed."), key: Date.now() });
      }
    },
    [sessionId, mergeServer]
  );
  const result = useMemo(() => {
    if (!lastOrder) return null;
    const applied = Array.isArray(coach.applied) ? coach.applied : [];
    const pending = Array.isArray(coach.pending) ? coach.pending : [];
    const srv = lastOrder.id ? [...applied, ...pending].find((o) => o.id === lastOrder.id) : null;
    const o = { ...lastOrder, ...(srv ? { status: srv.status, reason: srv.reason } : {}) };
    const f = friendlyOrder(o);
    return { ...f, key: `${lastOrder.key}-${f.status}` };
  }, [coach, lastOrder]);
  useEffect(() => {
    if (!result) return;
    setToast(result);
    flash("toast", () => setToast(null), result.status === "applying" ? 8000 : 3800);
  }, [result?.key]); // eslint-disable-line react-hooks/exhaustive-deps

  const canCoach = !!server && !booting && !serverFinal;
  const live = canCoach && !serverInt;
  userSideRef.current = userSide;
  const shorthanded = !!manpower.pp_side && manpower.pp_side !== userSide;
  const pullLegal = live && !shorthanded && period <= 4 && !coach.goalie_pulled;

  const doTimeout = () => {
    if (!live || coach.timeout_used) return;
    sendCoach("timeout", {});
  };
  const doPull = () => {
    if (coach.goalie_pulled) {
      sendCoach("pull_goalie", { pull: false });
      return;
    }
    if (!pullLegal) return;
    if (!pullArmed) {
      setPullArmed(true);
      flash("pull", () => setPullArmed(false), 4000);
      return;
    }
    setPullArmed(false);
    clearTimeout(timers.current.pull);
    sendCoach("pull_goalie", {});
  };

  /* ---------- alerts (revealed at the head) ---------- */
  const alert = useMemo(() => {
    const list = Array.isArray(view.alerts) ? view.alerts : [];
    return (
      list
        .filter(
          (a) =>
            a &&
            !dismissed.has(a.id) &&
            (has(a.pt) ? num(a.pt) <= headPt + 0.5 : !has(a.t) || num(a.t) <= gameSec + 0.5) &&
            (!has(a.ttl_sec) || !has(a.t) || gameSec - num(a.t) <= num(a.ttl_sec))
        )
        .sort((a, b) => ({ high: 3, med: 2, low: 1 }[b.severity] || 0) - ({ high: 3, med: 2, low: 1 }[a.severity] || 0) || num(b.seq) - num(a.seq))[0] || null
    );
  }, [view, dismissed, headPt, gameSec]);
  const dismissAlert = (id) => setDismissed((prev) => new Set([...prev, id]));

  /* ---------- coaching notifications (v4) ---------- */
  const notifList = useMemo(() => {
    // Items with pt can be read from the (ahead) server snapshot and revealed at the head; others wait for the displayed snapshot.
    const byId = new Map();
    (Array.isArray(view.notifications) ? view.notifications : []).forEach((n) => n && has(n.id) && byId.set(n.id, n));
    (Array.isArray(server?.notifications) ? server.notifications : []).forEach((n) => {
      if (n && has(n.id) && has(n.pt)) byId.set(n.id, { ...(byId.get(n.id) || {}), ...n });
    });
    return [...byId.values()].filter((n) => !has(n.pt) || num(n.pt) <= headPt + 0.5).sort((a, b) => ptOf(b, num(b.t)) - ptOf(a, num(a.t)));
  }, [view, server, headPt]);
  const notifById = useMemo(() => new Map(notifList.map((n) => [n.id, n])), [notifList]);
  const statusOf = useCallback(
    (n) => {
      if (nStatus[n.id]) return nStatus[n.id];
      const st = n.status || "new";
      if (st === "new" && has(n.expires_pt) && num(n.expires_pt) < headPt) return "expired";
      return st;
    },
    [nStatus, headPt]
  );
  const unread = notifList.filter((n) => !logSeen.has(n.id)).length;
  const ackNotif = useCallback(
    (id, status) => {
      setNStatus((p) => ({ ...p, [id]: status }));
      setCards((prev) => prev.filter((x) => x !== id));
      liveCoach(sessionId, { kind: "notification_ack", payload: { id, status } }).catch(() => {});
    },
    [sessionId]
  );
  const actNotif = (n, a) => {
    if (a?.order?.kind) sendCoach(a.order.kind, a.order.payload || {});
    ackNotif(n.id, "acted");
  };
  const dismissNotif = (n) => ackNotif(n.id, "dismissed");
  const setPauseCritical = (v) => {
    setPauseCriticalState(v);
    writeFlag(PAUSE_CRIT_KEY, v);
  };
  const toggleLog = () =>
    setLogOpen((o) => {
      if (!o) setLogSeen(new Set(notifList.map((n) => n.id)));
      return !o;
    });
  useEffect(() => {
    if (logOpen) setLogSeen(new Set(notifList.map((n) => n.id)));
  }, [logOpen, notifList]);
  const toggleStats = () =>
    setStatsOpen((o) => {
      if (!o) setDrawer(null);
      return !o;
    });
  const alertAction = (a) => {
    if (a.action.kind === "open_lines") setDrawer("coach");
    else sendCoach(a.action.kind, a.action.payload || {});
    dismissAlert(a.id);
  };

  /* ---------- game management ---------- */
  const togglePause = async () => {
    if (serverFinal) return;
    if (!held && !(serverPaused && playbackDone)) {
      setHeld(true);
      try {
        await livePause(sessionId);
        mergeServer({ status: "paused" });
      } catch {
        /* local hold still applies */
      }
    } else {
      setHeld(false);
      try {
        await liveResume(sessionId);
        const s = await liveState(sessionId);
        mergeServer({ status: s?.status, clock: s?.clock, coach: s?.coach });
      } catch (e) {
        setErr(errMsg(e, "Resume failed."));
      }
    }
  };
  // The backend doesn't pause at intermission: the next /advance skips past it. Only /resume when truly paused.
  const dropPuck = async () => {
    setHeld(false);
    setPuckDropped(true);
    setPeriodCard(null);
    queueSnapshot({ clock: { ...(serverRef.current?.clock || {}), intermission: false } }, pb.current.head);
    if (serverRef.current?.status === "paused") {
      try {
        await liveResume(sessionId);
      } catch (e) {
        setErr(errMsg(e, "Resume failed."));
      }
    }
  };
  useEffect(() => {
    if (puckDropped && srvStatus !== "intermission" && !server?.clock?.intermission) setPuckDropped(false);
  }, [puckDropped, srvStatus, server]);
  // The voices for a show are fetched before it needs them.
  const preShow = server?.pregame?.booth;
  const breakShow = server?.break_booth?.lines;
  const oddShow = oddity?.booth;
  useEffect(() => {
    [...Object.values(preShow || {}).flat(), ...(breakShow || []), ...(oddShow || [])].forEach((l) => l && (l.audio_url || l.audio_key) && prefetchClip(l));
  }, [preShow, breakShow, oddShow, prefetchClip]);
  // A line of the show that came up before the sound was on is still said if it is on screen.
  const showLineRef = useRef(null);
  const boothSay = booth.say;
  const sayLine = useCallback(
    (line) => {
      showLineRef.current = { line, at: Date.now() };
      boothSay(line);
    },
    [boothSay]
  );
  useEffect(() => {
    const last = showLineRef.current;
    if (soundOn && last && Date.now() - last.at < num(last.line?.dur, 3) * 700) boothSay(last.line);
  }, [soundOn]); // eslint-disable-line react-hooks/exhaustive-deps
  // The first click on the game turns its sound on, unless the sound was switched off here before.
  const startSoundRef = useRef(null);
  startSoundRef.current = turnSoundOn;
  useEffect(() => {
    if (readText(MUTED_KEY, ["yes", "no"], "no") === "yes") return undefined;
    const go = () => {
      window.removeEventListener("pointerdown", go);
      window.removeEventListener("keydown", go);
      startSoundRef.current();
    };
    window.addEventListener("pointerdown", go);
    window.addEventListener("keydown", go);
    if (navigator.userActivation?.hasBeenActive) go(); // the click that opened the game counts
    return () => {
      window.removeEventListener("pointerdown", go);
      window.removeEventListener("keydown", go);
    };
  }, []);
  const endIntro = useCallback(() => {
    setIntro(false);
    hushRef.current();
    sfxRef.current("charge");
    setGoalPulse((n) => n + 1);
  }, []);
  // The result saves itself at the final horn. 404 means it already had been.
  const saveResult = async () => {
    setSaveState("saving");
    try {
      const done = await liveCommit(sessionId);
      try {                                                // series won, knocked out, champions: shown on the bracket
        if (done?.day_result?.events?.length) window.sessionStorage.setItem("dynasty_playoff_events", JSON.stringify({ sessionId, events: done.day_result.events }));
      } catch {
        /* the result itself is saved */
      }
      setSaveState("saved");
    } catch (e) {
      if (e?.response?.status === 404) setSaveState("saved");
      else {
        setSaveState("failed");
        setErr(errMsg(e, "The result did not save."));
      }
    }
  };

  /* ---------- keyboard ---------- */
  const keysRef = useRef(() => {});
  keysRef.current = (e) => {
    const tag = String(e.target?.tagName || "").toLowerCase();
    if (tag === "input" || tag === "select" || tag === "textarea" || e.metaKey || e.ctrlKey || e.altKey) return;
    const k = e.key;
    if (tapeOn) {
      if (k === "Escape" || k === "r" || k === "R") tapeCtl.close();
      else if (k === " " || k === "Spacebar") tapeCtl.toggle();
      else if (k === "ArrowLeft" || k === "ArrowRight") tapeCtl.step(k === "ArrowLeft" ? -1 : 1);
      else return;
      e.preventDefault();
      return;
    }
    if (k === "Escape") {
      if (help) setHelp(false);
      else if (confirm) setConfirm(null);
      else if (logOpen) setLogOpen(false);
      else if (soundMenu) setSoundMenu(false);
      else if (replay) skipReplay();
      else if (intro) endIntro();
      else setDrawer(null);
      return;
    }
    if (k === " " || k === "Spacebar") {
      e.preventDefault();
      if (intro) endIntro();
      else togglePause();
    } else if (k >= "0" && k <= "4") setSpeed(SPEEDS[Number(k)]);
    else if (k === "f" || k === "F") toggleFull();
    else if (k === "b" || k === "B") {
      const at = WATCH_MODES.findIndex((m) => m[0] === watch);
      setWatch(WATCH_MODES[(at + 1) % WATCH_MODES.length][0]);
    }
    else if (k === "t" || k === "T") doTimeout();
    else if (k === "g" || k === "G") doPull();
    else if (k === "l" || k === "L") setDrawer((d) => (d === "coach" ? null : "coach"));
    else if (k === "h" || k === "H" || k === "?") setHelp((h) => !h);
    else if (k === "m" || k === "M") toggleSound();
    else if (k === "r" || k === "R") {
      if (replay) skipReplay();
      else if (canTape) startTape();
    } else if (k === "s" || k === "S") toggleStats();
    else if (k === "n" || k === "N") toggleLog();
    else if (k === "i" || k === "I") toggleAngle();
    else if (angle === "ice" && (k === "q" || k === "Q" || k === "e" || k === "E")) rinkApi.current?.turn(k === "q" || k === "Q" ? -30 : 30);
    else if (angle === "ice" && (k === "+" || k === "=" || k === "-")) rinkApi.current?.zoom(k === "-" ? 0.8 : 1.25);
    else if (k === "v" || k === "V") setNames(names === "key" ? "all" : names === "all" ? "off" : "key");
  };
  useEffect(() => {
    const h = (e) => keysRef.current(e);
    window.addEventListener("keydown", h);
    return () => window.removeEventListener("keydown", h);
  }, []);

  // New priority 2-3 notes pop as cards; priority 1 only lands in the log. Cards fold into the bell quickly.
  useEffect(() => {
    const fresh = notifList.filter((n) => !seenNotif.current.has(n.id));
    if (!fresh.length) return;
    fresh.forEach((n) => seenNotif.current.add(n.id));
    const pop = fresh.filter((n) => statusOf(n) === "new" && (num(n.priority, 1) >= 2 || (n.actions || []).length > 0));
    if (!pop.length) return;
    const ids = pop.map((n) => n.id);
    ids.forEach((id) => cardAt.current.set(id, [headPt, Date.now()]));
    setCards((prev) => [...ids, ...prev.filter((id) => !ids.includes(id))].slice(0, 3));
    if (pop.some((n) => num(n.priority) >= 3)) {
      sfxRef.current("alert");
      if (pauseCritical && !heldRef.current && !serverFinal) togglePause();
    }
  }, [notifList]); // eslint-disable-line react-hooks/exhaustive-deps

  // A card stays for a stretch of the game, and never less than a few real seconds. It folds into the bell unanswered, not dismissed.
  useEffect(() => {
    setCards((prev) => {
      const next = prev.filter((id) => {
        const [p, at] = cardAt.current.get(id) || [headPt, Date.now()];
        const n = notifById.get(id);
        return headPt - p < (num(n?.priority, 2) >= 3 ? 90 : 35) || Date.now() - at < 9000;
      });
      return next.length === prev.length ? prev : next;
    });
  }, [headPt, notifById]);

  // Final horn once the viewer reaches the end.
  const finalOnce = useRef(false);
  useEffect(() => {
    if (isFinal && !finalOnce.current) {
      finalOnce.current = true;
      sfxRef.current("horn");
      saveResult();
    }
  }, [isFinal]); // eslint-disable-line react-hooks/exhaustive-deps

  const stars = useMemo(() => {
    const srv = isFinal && Array.isArray(server?.final?.stars) && server.final.stars.length ? server.final.stars : null;
    if (srv)
      return srv.slice(0, 3).map((x) => {
        const pid = x.player_id ?? x.id;
        const r = rosterRef.current.get(String(pid)) || {};
        return { id: String(pid ?? x.name), side: x.side || r.side || "home", name: x.name || r.name || "", line: x.line || "", face: facePlayer(pid, x, rosterRef.current, teams), fromServer: true };
      });
    if (!(isFinal || intermission)) return [];
    return deriveStars(events).map((x) => ({ ...x, face: facePlayer(x.id, { name: x.name, side: x.side, ...(x.goalie ? { position: "G" } : {}) }, rosterRef.current, teams) }));
  }, [isFinal, intermission, events, server, teams]);
  // The box score shows the shots you have seen, not the ones the sim has already played ahead.
  const shownStats = useMemo(() => {
    const st = view.stats;
    if (!st || isFinal) return st;
    // Shots, goals against and saves all come from what has been shown, so the three always add up.
    const row = (side) => {
      const opp = otherSide(side);
      const saves = Math.max(0, num(sog[opp]) - num(score[opp]));
      return { ...(st[side] || {}), sog: sog[side], saves, sv_pct: sog[opp] ? saves / sog[opp] : null };
    };
    return { ...st, home: row("home"), away: row("away") };
  }, [view.stats, sog, score, isFinal]);
  const benchIds = useMemo(() => {
    const out = { home: [], away: [] };
    const on = new Set(onIce.map((p) => p.id));
    pb.current.pens.forEach((p) => on.add(p.id)); // a man in the box is not on the bench
    roster.forEach((p, id) => {
      if (out[p.side] && !on.has(id) && upper(p.pos || p.position) !== "G") out[p.side].push(id);
    });
    return out;
  }, [roster, onIce]);
  const teamStyle = (s) => (s ? colors[s]?.chip : undefined);
  const tags = replay
    ? []
    : [
        arm ? { key: `arm${arm.kind}${arm.side}`, kind: "arm", style: teamStyle(arm.side), text: arm.kind === "icing" ? "Icing?" : "Delayed offside", sub: arm.kind === "icing" ? `${teams?.[arm.side]?.abbr || ""} iced it · Race to the dots` : `${teams?.[arm.side]?.abbr || ""} must leave the zone` } : null,
        delayed ? { key: "delay", kind: "delay", text: `Delayed penalty${delayed.side ? ` · ${teams?.[delayed.side]?.abbr || ""}` : ""}` } : null,
        refCall ? { key: `r${refCall.key}`, kind: "ref", text: refCall.text } : null,
        banner ? { key: `b${banner}`, kind: "banner", text: banner } : null,
        foWin ? { key: `f${foWin.key}`, kind: "team", style: teamStyle(foWin.side), text: `${teams?.[foWin.side]?.abbr || ""} win the draw` } : null,
        danger ? { key: `d${danger.key}`, kind: "team", style: teamStyle(danger.side), text: danger.text } : null,
        trick ? { key: `t${trick.key}`, kind: "team", style: teamStyle(trick.side), text: trick.text } : null,
        hit ? { key: `h${hit.key}`, kind: "team", style: teamStyle(hit.side), text: hit.text } : null,
        chant && !stopped ? { key: `c${view.crowd?.chant_n}${chant}`, kind: "stat", text: `${view.crowd?.chant_side === "away" ? `${teams?.away?.name || "Visiting"} fans` : "The crowd"}: ${chant}` } : null,
        statPop ? { key: `p${statPop.key}`, kind: "stat", text: `${statPop.name}: ${statPop.text}` } : null,
        dramaText ? { key: "drama", kind: "drama", text: dramaText } : null,
      ]
        .filter(Boolean)
        .slice(0, delayed ? 2 : 1); // one thing at a time; a penalty on the way always stays up
  const shownCards = cards.map((id) => notifById.get(id)).filter((n) => n && statusOf(n) === "new");
  const alertNote = alert && alert.action?.kind && !shootout && !shownCards.length ? { id: alert.id, label: "From the bench", priority: alert.severity === "high" ? 3 : 2, title: alert.text, body: ALERT_WHY[alert.action.kind], actions: alert.action?.kind ? [{ label: ALERT_DO[alert.action.kind] || KIND_LABEL[alert.action.kind] || "Do it", order: alert.action }] : [], _alert: alert } : null;
  const note = shownCards[0] || alertNote;

  const analytics = view.analytics || server?.analytics || null;
  const onIceIds = useMemo(() => ({ home: onIce.filter((p) => p.side === "home").map((p) => p.id), away: onIce.filter((p) => p.side === "away").map((p) => p.id) }), [onIce]);
  const allowedKinds = server?.coach?.allowed || server?.coach?.allowed_kinds || server?.flags?.coach_kinds || null;
  const goals = useMemo(() => {
    const off = new Set(events.filter((e) => e.type === "review" && e.meta?.won).map((e) => e.meta.goal_seq));
    return events.filter((e) => e.type === "goal" && !off.has(e.seq));
  }, [events]);
  const soTries = useMemo(() => events.filter((e) => e.type === "shootout_attempt"), [events]);
  const ozKind = Array.isArray(allowedKinds) ? OZ_KINDS.find((k) => allowedKinds.includes(k)) || null : null;

  /* ---------- overlays ---------- */
  let overlay = null;
  if (isFinal) {
    const fin = server?.final || {};
    const fs_ = server?.score || score;
    overlay = (
      <FinalCard
        decision={fin.decision}
        score={fs_}
        sog={{ home: server?.stats?.home?.sog ?? sog.home, away: server?.stats?.away?.sog ?? sog.away }}
        stats={server?.stats || view.stats}
        goals={goals}
        shootout={soTries}
        stars={stars}
        teams={teams}
        colors={colors}
        winner={fin.winner_side || (num(fs_.home) > num(fs_.away) ? "home" : "away")}
        userSide={userSide}
        saveState={saveState}
        onContinue={() => onExit?.()}
        onRetry={saveResult}
      />
    );
  } else if (hold && playbackDone && hold.kind === "shootout") {
    overlay = <ShootoutPick hold={hold} teams={teams} userSide={userSide} colors={colors} onSend={(ids) => sendCoach("shootout_order", { shooters: ids, go: true })} />;
  } else if (hold && playbackDone && hold.kind === "kick") {
    overlay = <KickReview hold={hold} teams={teams} colors={colors} roster={roster} when={hold.when} onDone={() => sendCoach("kick_ruling", {})} />;
  } else if (hold && playbackDone) {
    overlay = <ChallengeCard hold={hold} teams={teams} userSide={userSide} colors={colors} roster={roster} score={score} when={hold.when} onAnswer={(go) => {
          if (go) Object.assign(board.current, { kept: score, at: Date.now() });
          sendCoach("challenge", { go });
        }} />;
  } else if ((intermission || (periodCard && !decided)) && !(drawer === "coach")) {
    overlay = (
      <Intermission
        period={periodCard?.period || view.clock?.period}
        score={score}
        sog={sog}
        stats={shownStats}
        goals={goals}
        stars={stars}
        teams={teams}
        colors={colors}
        roster={roster}
        rafters={server?.rafters}
        booth={server?.break_booth?.lines}
        onSay={sayLine}
        onHush={booth.hush}
        onCue={(k) => sfxRef.current(k)}
        onPlan={() => setDrawer("coach")}
        onGo={intermission ? dropPuck : () => setPeriodCard(null)}
      />
    );
  } else if (intro) {
    overlay = (
      <PregameShow
        data={server?.pregame}
        teams={teams}
        colors={colors}
        roster={roster}
        userSide={userSide}
        rivalry={num(view.crowd?.rivalry?.tier) > 0 ? view.crowd.rivalry.name || "Rivalry night" : ""}
        night={server?.series ? seriesLine(server.series, teams) : (server?.honour_night || []).join(" · ")}
        held={drawer === "coach"}
        rafters={server?.rafters}
        onCue={(k) => sfxRef.current(k)}
        onSay={sayLine}
        onMusic={crowdAudio.tape}
        onDone={endIntro}
      />
    );
  } else if (oddity) {
    overlay = (
      <Interlude
        key={oddity.key}
        kind={oddity.kind}
        booth={oddity.booth}
        teams={teams}
        colors={colors}
        roster={roster}
        rafters={server?.rafters}
        onCue={(k) => sfxRef.current(k)}
        onSay={sayLine}
        onDone={() => {
          booth.hush();
          setOddity(null);
        }}
      />
    );
  } else if (isPausedView && !tapeOn) {
    overlay = (
      <div className="lg-hold is-pause">
        <span className="lg-stamp is-big">Paused</span>
        <button type="button" className="lg-btn is-lg" onClick={togglePause} title="Space">
          Resume
        </button>
        <button type="button" className="lg-btn is-lg is-tape" onClick={startTape} disabled={!taped || simToEnd} title={taped ? "R" : "Nothing to replay yet"}>
          Watch replay
        </button>
      </div>
    );
  }

  const canTape = !!server && !isFinal && !simToEnd && !tapeOn && taped && (!overlay || isPausedView);

  if (!server) {
    return (
      <div className="lg-root lg-root--boot">
        <div className="lg-bootcard">
          {booting && !err ? (
            <>
              <span className="lg-stamp is-big">Dropping the puck…</span>
              <p>Building tonight's game.</p>
            </>
          ) : (
            <>
              <span className="lg-stamp is-big">No live game</span>
              <p>{err || "The sim didn't return a game."}</p>
              <button type="button" className="lg-btn" onClick={() => onExit?.()}>
                Back to calendar
              </button>
            </>
          )}
        </div>
      </div>
    );
  }

  const drawerBody =
    drawer === "coach" ? (
      <CoachBoard
        bench={server.bench || view.bench}
        coach={coach}
        live={canCoach}
        onCoach={sendCoach}
        chip={userSide ? colors[userSide]?.chip : undefined}
        shootout={<ShooterPicker players={(view.bench || server.bench)?.players || []} order={(coach.shootout_order || []).map(String)} onSet={(ids) => sendCoach("shootout_order", { shooters: ids })} live={canCoach} />}
        pull={
          <button type="button" className="lg-btn is-ghost" disabled={coach.goalie_pulled ? !live : !pullLegal} onClick={doPull}>
            {coach.goalie_pulled ? "Put the goalie back in" : pullArmed ? "Sure? Click again" : "Pull the goalie"}
          </button>
        }
      />
    ) : drawer === "game" ? (
      <GamePanel
        stats={shownStats}
        events={events}
        teams={teams}
        colors={colors}
        names={names}
        onNames={setNames}
        watch={watch}
        onWatch={setWatch}
        replaysOn={replaysOn}
        onReplays={toggleReplays}
        ice3d={angle === "ice"}
        onIce3d={toggleAngle}
      />
    ) : null;

  const dramaClass = drama ? ` is-drama is-${drama.split("-")[0]}` : "";
  return (
    <div className={`lg-root${dramaClass}${celebration ? " is-goal" : ""}${replay ? " is-replay" : ""}${tapeOn ? " is-tape" : ""}`}>

      <main className={`lg-stage${drama ? ` is-${drama.split("-")[0]}` : ""}${(tapeOn ? tapeLook.cam === "ice" : angle === "ice") ? " is-3d" : ""}${statsOpen && statsPinned ? " has-an-pinned" : ""}`}>
        <header className="lg-top">
          <Scorebug
            momentum={view.momentum}
            teams={teams}
            colors={colors}
            score={isFinal ? server.score || score : score}
            sog={isFinal && server.stats ? { home: server.stats.home?.sog, away: server.stats.away?.sog } : sog}
            period={period}
            clockText={clockText}
            manpower={manpower}
            flashSide={celebration?.side}
            final={isFinal ? server.final || {} : null}
            intermission={intermission}
            late={late}
            stopped={stopped && !intermission && !isFinal}
            context={context}
          />
          {!shootout ? <ChanceBox side={userSide} teams={teams} score={isFinal ? server.score || score : score} xg={xg} last={xg.last} /> : null}
        </header>
        <div className="lg-above">
          {ruling && !overlay ? <WhistleCard stop={ruling} teams={teams} colors={colors} /> : stop && !overlay && !replay ? <WhistleCard stop={stop} teams={teams} colors={colors} /> : <Ribbon tag={overlay ? null : playOn?.mine && !replay ? { key: `mine${playOn.name}`, kind: "mine", text: `Your play: ${playOn.name}` } : tags[0]} />}
          {shootout && !overlay ? <ShootoutBoard attempts={soTries} teams={teams} colors={colors} /> : null}
        </div>
        <LiveRink
          apiRef={rinkApi}
          mapRef={mapRef}
          colors={colors}
          teams={teams}
          roster={roster}
          bench={benchIds}
          names={names}
          full={fullRink}
          view={tapeOn ? (tapeLook.cam === "ice" ? "ice" : null) : angle === "ice" ? "ice" : null}
          rafters={server.rafters}
          mood={num(view.crowd?.level, 0.25)}
          celebration={shootout ? null : celebration}
          replay={replay}
          wipe={overlay ? null : wipe}
          onSkipReplay={skipReplay}
          note={overlay ? null : aside}
          buffering={buffering && !overlay}
        />
        {!overlay ? (
          <div className="lg-mapcell">
            <canvas ref={mapRef} className="lg-minimap" width="216" height="96" aria-label="Map of the whole rink" />
          </div>
        ) : null}
        <div className="lg-below">
          <div className="lg-talk">
            {scorer && !overlay ? null : <PuckCard id={onPuck} loose={puckLoose} roster={roster} colors={colors} teams={teams} />}
            {scorer && !overlay ? <ScorerCard card={scorer} colors={colors} teams={teams} /> : <Caption line={captionLine} live={captionLive} talking={aiVoice ? ai.speaking : booth.speaking} off={!soundOn || !prefs.voice} onVoice={hearOn} />}
          </div>
          <div className="lg-side" aria-live="polite">
              <OnIceStrip onIce={onIce} roster={roster} colors={colors} teams={teams} analytics={analytics} shiftStart={pb.current.shiftStart} gameSec={gameSec} shapes={shapes} playOn={playOn} />
          </div>
        </div>
        {note && live && !overlay && !replay ? (
          <div className="lg-popup" aria-live="polite">
              <NotifCard
                key={note.id}
                n={note}
                onAct={note._alert ? () => alertAction(note._alert) : actNotif}
                onDismiss={note._alert ? () => dismissAlert(note.id) : dismissNotif}
                live={live}
                more={Math.max(0, shownCards.length - 1)}
              />
          </div>
        ) : null}
        {statsOpen ? (
          <StatsPanel
            crew={server.officials}
            events={events}
            an={analytics}
            roster={roster}
            colors={colors}
            teams={teams}
            userSide={userSide}
            bench={view.bench || server.bench}
            onIceIds={onIceIds}
            pinned={statsPinned}
            onPin={() => setStatsPinned((p) => !p)}
            onClose={() => setStatsOpen(false)}
            onCoach={sendCoach}
            live={canCoach}
            ozKind={ozKind}
          />
        ) : null}
        {overlay ? <div className="lg-cover">{overlay}</div> : null}
        {drawer ? (
          <section className={`lg-drawer is-${drawer}`} aria-label={DOCK_TABS.find((d) => d[0] === drawer)?.[1]}>
            <button type="button" className="lg-drawer__x lg-btn is-ghost is-sm" onClick={() => setDrawer(null)} title="Close (Esc)">
              {drawer === "coach" ? "Back to the game" : "Close"}
            </button>
            {drawerBody}
          </section>
        ) : null}
      </main>

      {tapeOn ? <TapeDeck tape={tapeNow} ctl={tapeCtl} look={tapeLook} colors={colors} clockOf={tapeClock} /> : null}
      <footer className="lg-dock" hidden={tapeOn}>
        <nav className="lg-tabs" aria-label="Coaching">
          {DOCK_TABS.filter(([k]) => k !== "coach" || !isFinal).map(([k, label, tip]) => (
            <button key={k} type="button" className={`lg-tab${drawer === k ? " is-on" : ""}`} onClick={() => {
                if (statsOpen && !statsPinned) setStatsOpen(false);
                setDrawer((d) => (d === k ? null : k));
              }} title={tip} aria-expanded={drawer === k}>
              <TabIcon k={k} />
              {label}
            </button>
          ))}
          <button type="button" className={`lg-tab${statsOpen ? " is-on" : ""}`} onClick={toggleStats} title="Line, player, team and goalie analytics (S)" aria-expanded={statsOpen}>
            <TabIcon k="stats" />
            Stats
          </button>
        </nav>
        {toast ? (
          <div key={toast.key} className={`lg-ordertoast is-${toast.status}`} aria-live="polite">
            {toast.text}
          </div>
        ) : null}
          <div className="lg-transport" role="group" aria-label="Playback">
            <span className={`lg-live${isFinal ? " is-final" : isPausedView ? " is-paused" : replay ? " is-replay" : ""}`}>
              <i />
              {isFinal ? "Final" : isPausedView ? "Paused" : replay ? "Replay" : intermission ? "Int." : "Live"}
            </span>
            <button type="button" className={`lg-playbtn${held ? " is-paused" : ""}`} onClick={togglePause} disabled={isFinal} title="Pause / resume (Space)" aria-label={held ? "Resume" : "Pause"}>
              <i />
            </button>
            <button type="button" className="lg-btn lg-tapebtn" onClick={startTape} disabled={!canTape} title="Stop the game and look at the last play again (R)">
              Replay
            </button>
            <div className="lg-speed" role="radiogroup" aria-label="Playback speed">
              {SPEEDS.map((s, i) => (
                <button key={s} type="button" role="radio" aria-checked={speed === s} className={speed === s ? "is-on" : ""} onClick={() => setSpeed(s)} disabled={isFinal} title={`${s < 1 ? "Slow motion, for studying a play" : s === 1 ? "True speed" : "Fast-forward"} (${i})`}>
                  {speedName(s)}
                </button>
              ))}
            </div>
            <select className="lg-select lg-watch" value={watch} onChange={(e) => setWatch(e.target.value)} disabled={isFinal} aria-label="How much of the game to show" title={`${WATCH_MODES.find((m) => m[0] === watch)?.[2]} (B)`}>
              {WATCH_MODES.map(([k, l]) => (
                <option key={k} value={k}>
                  {l}
                </option>
              ))}
            </select>
          </div>
          <div className="lg-views" role="radiogroup" aria-label="Camera">
            {[["tv", "TV", "The broadcast camera, fixed above the boards"], ["ice", "3D", "The big 3D rink: drag to go all the way round (I)"], ["full", "Rink", "The whole sheet at once (F)"]].map(([k, l, tip]) => {
              const now = angle === "ice" ? "ice" : fullRink ? "full" : "tv";
              return (
                <button key={k} type="button" role="radio" aria-checked={now === k} className={now === k ? "is-on" : ""} title={tip} onClick={() => pickView(k)}>
                  {l}
                </button>
              );
            })}
          </div>
        <div className="lg-calls" hidden={isFinal}>
          <button type="button" className="lg-call" disabled={serverFinal || simToEnd} onClick={() => setConfirm("sim")} title="Play the rest without watching">
            <b>{simToEnd ? "Simming…" : "Sim to end"}</b>
            <small>skip to the final</small>
          </button>
          <button type="button" className={`lg-call${coach.timeout_used ? " is-used" : ""}`} disabled={!live || !!coach.timeout_used} onClick={doTimeout} title={coach.timeout_used ? "Timeout already used" : "Call your one timeout (T)"}>
            <b>{coach.timeout_used ? "Timeout used" : "Timeout"}</b>
            <small>{coach.timeout_used ? "one per game" : "T"}</small>
          </button>
          {coach.goalie_pulled ? (
            <button type="button" className="lg-call is-hot" disabled={!live} onClick={doPull} title="Put the goalie back in (G)">
              <b>Recall goalie</b>
              <small>net is empty</small>
            </button>
          ) : (
            <button
              type="button"
              className={`lg-call${pullArmed ? " is-armed" : ""}`}
              disabled={!pullLegal}
              onClick={doPull}
              title={shorthanded ? "Not while you are short a man" : pullArmed ? "Click again to confirm" : "Extra attacker, empty net (G, press twice)"}
            >
              <b>{pullArmed ? "Confirm pull?" : "Pull goalie"}</b>
              <small>{pullArmed ? "click again" : shorthanded ? "not shorthanded" : "G ×2"}</small>
            </button>
          )}
        </div>
        <div className="lg-desk">
          {!soundOn ? (
            <button type="button" className="lg-btn lg-soundon" onClick={turnSoundOn} title="Turn on crowd and commentary (M)">
              Sound on
            </button>
          ) : (
            <div className="lg-soundwrap">
              <button
                type="button"
                className={`lg-voice${neural ? " is-neural" : " is-browser"}${(aiVoice ? ai.speaking : booth.speaking) ? " is-speaking" : ""}${prefs.voice ? "" : " is-muted"}`}
                onClick={() => setSoundMenu((v) => !v)}
                title={neural ? "Natural neural voices from the local voice worker" : "Sound and commentary settings"}
              >
                <i />
                <span>
                  {voiceLabel}
                </span>
              </button>
              {soundMenu ? (
                <div className="lg-pop">
                  <p className={`lg-boothstate${neural ? " is-ok" : ""}`}>
                    <b>{neural ? "Announcers ready" : aiVoice ? "AI booth" : ttsStatus?.worker === "up" ? "Announcers loading" : "Natural voices are off"}</b>
                    {neural ? "No sound? Check that Windows itself is not muted." : aiVoice ? ai.status : ttsStatus?.worker === "up" ? "The first lines take a few seconds." : "Run backend/start_tts.ps1 once."}
                  </p>
                  <label className="lg-check">
                    <input type="checkbox" checked={prefs.voice} onChange={() => updatePrefs({ voice: !prefs.voice })} /> Announcers
                  </label>
                  <label className="lg-field">
                    <span>Announcer volume {Math.round(prefs.voiceVolume * 100)}%</span>
                    <input className="lg-vol" type="range" min="0" max="1" step="0.05" value={prefs.voiceVolume} onChange={(e) => updatePrefs({ voiceVolume: Number(e.target.value) })} />
                  </label>
                  {!aiVoice && neural && ttsStatus.choices?.length
                    ? [["pbp", "Play-by-play voice"], ["color", "Co-host voice"]].map(([seat, label]) => (
                        <label className="lg-field" key={seat}>
                          <span>{label}</span>
                          <select className="lg-select" value={ttsStatus.voices?.en?.[seat] || ""} onChange={(e) => liveTtsVoices({ [seat]: e.target.value }).then(setTtsStatus).catch(() => {})}>
                            {ttsStatus.choices.map((c) => (
                              <option key={c.id} value={c.id} disabled={c.id === ttsStatus.voices?.en?.[seat === "pbp" ? "color" : "pbp"]}>
                                {c.label}
                              </option>
                            ))}
                          </select>
                        </label>
                      ))
                    : null}
                  {neural ? (
                    <button type="button" className="lg-btn is-sm" onClick={hearVoice}>
                      Test the voice
                    </button>
                  ) : null}
                  {heard ? <p className="lg-pop__note" role="status">{heard}</p> : null}
                  <label className="lg-check">
                    <input type="checkbox" checked={prefs.crowd} onChange={() => updatePrefs({ crowd: !prefs.crowd })} /> Crowd &amp; rink sounds
                  </label>
                  <label className="lg-field">
                    <span>Crowd volume {Math.round(prefs.volume * 100)}%</span>
                    <input className="lg-vol" type="range" min="0" max="1" step="0.05" value={prefs.volume} onChange={(e) => updatePrefs({ volume: Number(e.target.value) })} />
                  </label>
                  <details className="lg-more">
                    <summary>Language and other voices</summary>
                  <label className="lg-field">
                    <span>Language</span>
                    <select className="lg-select" value={lang} onChange={(e) => pickLang(e.target.value)}>
                      {languages.map((l) => (
                        <option key={l.code} value={l.code}>
                          {l.label}
                        </option>
                      ))}
                    </select>
                  </label>
                  <p className="lg-pop__note">
                    {aiVoice ? "The AI booth generates its own play-by-play." : neural ? "Two announcers, made on this computer. A new choice is heard from the next line on." : "The browser voice below reads the commentary. Run backend/start_tts.ps1 once for natural voices."}
                  </p>
                  <p className="lg-pop__note">AI broadcast · Paid OpenAI Realtime. Sends selected player names and play details. AI-generated voice, no microphone.</p>
                  <label className="lg-check">
                    <input type="checkbox" checked={aiVoice} onChange={e=>{setAiVoice(e.target.checked);if(e.target.checked)updatePrefs({voice:true});}}/> Generate live commentary
                  </label>
                  {aiVoice && <p className="lg-pop__note" role="status">{ai.status || "Commentary off"}</p>}
                  {!aiVoice && !neural && BROWSER_VOICE && booth.choices && booth.choices.length ? (
                    <>
                      <label className="lg-field">
                        <span>Browser play-by-play voice</span>
                        <select className="lg-select" value={booth.pbpName} onChange={(e) => booth.setPbpPick(e.target.value)}>
                          {booth.choices.map((c) => (
                            <option key={c.name} value={c.name}>
                              {c.natural ? "★ " : ""}
                              {c.name}
                            </option>
                          ))}
                        </select>
                      </label>
                      <label className="lg-field">
                        <span>Browser analyst voice</span>
                        <select className="lg-select" value={booth.colorName || "__same__"} onChange={(e) => booth.setColorPick(e.target.value)}>
                          <option value="__same__">Same voice, lower pitch</option>
                          {booth.choices
                            .filter((c) => c.name !== booth.pbpName)
                            .map((c) => (
                              <option key={c.name} value={c.name}>
                                {c.natural ? "★ " : ""}
                                {c.name}
                              </option>
                            ))}
                        </select>
                      </label>
                      <label className="lg-field">
                        <span>Voice speed {Math.round(booth.rateMul * 100)}%</span>
                        <input type="range" min="0.8" max="1.5" step="0.05" value={booth.rateMul} onChange={(e) => booth.setRateMul(e.target.value)} />
                      </label>
                    </>
                  ) : null}
                  <p className="lg-pop__note" hidden={!!neural}>
                    ★ = natural-sounding browser voice.
                    {!booth.hasNatural ? " Only robotic browser voices found — Microsoft Edge has free natural ones (Aria, Guy, Jenny)." : ""}
                    {booth.stalls ? ` Speech engine stalled ${booth.stalls}× and was restarted.` : ""}
                  </p>
                  {booth.status === "novoice" ? <p className="lg-pop__note">Add a {langLabel} voice in Windows: Settings → Time &amp; language → Speech → Add voices.</p> : null}
                  </details>
                  <button type="button" className="lg-btn is-ghost is-sm" onClick={toggleSound}>
                    Mute all (M)
                  </button>
                </div>
              ) : null}
            </div>
          )}
          <div className="lg-bellwrap">
            <button type="button" className={`lg-bell${unread ? " has-unread" : ""}${logOpen ? " is-on" : ""}`} onClick={toggleLog} title="Coaching log (N)" aria-label={`Coaching log, ${unread} unread`}>
              <svg viewBox="0 0 20 20" aria-hidden="true">
                <path d="M10 2.5c-3 0-5 2.3-5 5.2v3.6L3.4 14h13.2L15 11.3V7.7c0-2.9-2-5.2-5-5.2zM8 15.5a2 2 0 0 0 4 0" />
              </svg>
              {unread ? <em>{unread > 9 ? "9+" : unread}</em> : null}
            </button>
            {logOpen ? (
              <NotifLog
                list={notifList}
                statusOf={statusOf}
                onAct={actNotif}
                onDismiss={dismissNotif}
                live={live}
                pauseCritical={pauseCritical}
                setPauseCritical={setPauseCritical}
                onClose={() => setLogOpen(false)}
              />
            ) : null}
          </div>
          <button type="button" className="lg-help-btn" onClick={() => setHelp(true)} title="How this screen works (H)" aria-label="Help">
            ?
          </button>
        </div>
      </footer>

      {help ? <Help colors={colors} teams={teams} onClose={() => setHelp(false)} /> : null}

      {confirm ? (
        <div className="lg-modal" role="dialog" aria-modal="true">
          <div className="lg-confirm">
            <h2>Sim to the end?</h2>
            <p>The rest of the game is played without you watching. The score so far stays, and you cannot coach after this.</p>
            <div className="lg-confirm__row">
              <button type="button" className="lg-btn is-ghost" onClick={() => setConfirm(null)}>
                Keep watching
              </button>
              <button
                type="button"
                className="lg-btn"
                onClick={() => {
                  setConfirm(null);
                  setIntro(false);
                  setDrawer(null);
                  setPeriodCard(null);
                  setSimToEnd(true);
                  if (held) togglePause();
                  else if (serverInt) dropPuck();
                }}
              >
                Sim to end
              </button>
            </div>
          </div>
        </div>
      ) : null}

      {!tapeOn && coach.argue && !overlay && pb.current.head >= num(coach.argue.pt) - 0.2 && pb.current.head < num(coach.argue.until) ? <ArgueBar card={coach.argue} onArgue={() => sendCoach("argue", {})} /> : null}
      {err ? (
        <div className="lg-toast" role="alert">
          <b>!</b>
          <span>{err}</span>
          <button type="button" className="lg-btn is-ghost is-sm" onClick={() => setErr("")}>
            OK
          </button>
        </div>
      ) : null}
    </div>
  );
}
