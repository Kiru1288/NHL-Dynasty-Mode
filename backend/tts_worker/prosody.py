"""Commentary prosody planning for the live-game TTS (stdlib only).

Shared by the FastAPI-side client (services/live_tts.py) and the worker
(tts_worker/worker.py) so that both compute the same speed for a line (the
speed is part of the clip cache key).

  speed_for(profile, hint, speaker)  -> float     profile/hint -> engine speed
  tone_for(profile, hint, speaker)   -> float     -1 low and mellow .. 0 plain talk .. +1 screaming
  priority_for(profile, hint, text, lang, speaker) -> int   queue priority
  clean_text(text)                    -> str       TTS-safe text
  plan_segments(text, lang, profile, hint, speaker) -> [Segment]
  apply_pronunciations(text, lang)    -> [(kind, str)]  kind "text" | "ipa"
  pron_version()                      -> str       hash of the override table
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import unicodedata
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

# --------------------------------------------------------------------------
# speed

# profile -> (base, lo, hi). Kokoro speed > 1 = faster; Piper uses 1/speed.
PROFILE_SPEED: Dict[str, Tuple[float, float, float]] = {
    "hype": (1.20, 1.15, 1.25),
    "build": (1.10, 1.06, 1.14),
    "calm": (1.05, 1.02, 1.08),
    "somber": (0.95, 0.92, 0.98),
}
_DEFAULT_PROFILE = "calm"


def norm_profile(profile: Any) -> str:
    p = str(profile or "").strip().lower()
    return p if p in PROFILE_SPEED else _DEFAULT_PROFILE


def _hint(hint: Any) -> Tuple[float, str, int]:
    """(energy 0..1, pace slow|normal|fast, pause_before_ms) from a hint dict (or None)."""
    energy, pace, pause = 0.5, "normal", 0
    if isinstance(hint, dict):
        try:
            energy = float(hint.get("energy", 0.5))
        except (TypeError, ValueError):
            energy = 0.5
        pace = str(hint.get("pace") or "normal").lower()
        try:
            pause = int(hint.get("pause_before_ms") or 0)
        except (TypeError, ValueError):
            pause = 0
    energy = min(1.0, max(0.0, energy))
    if pace not in ("slow", "normal", "fast"):
        pace = "normal"
    return energy, pace, max(0, min(pause, 3000))


def speed_for(profile: Any, hint: Any = None, speaker: str = "pbp") -> float:
    """Engine speed for a line. Rounded to 0.01 so the cache key is stable."""
    energy, pace, _ = _hint(hint)
    s = TONE_SPEED[tone_name(profile, hint)] + (energy - 0.5) * 0.06
    if pace == "fast":
        s += 0.02
    elif pace == "slow":
        s -= 0.03
    if speaker == "color":                    # the analyst talks a touch slower
        s -= 0.03
    elif speaker == "pa":
        s = 0.88
    return round(min(1.22, max(0.86, s)), 2)


#: Named deliveries -> how far up (excited, high) or down (low, mellow) the voice goes. Same man, different mood.
TONES: Dict[str, float] = {"scream": 0.74, "excited": 0.50, "urgent": 0.30, "bright": 0.14, "talk": 0.0, "warm": -0.24, "low": -0.46, "grave": -0.62}
TONE_SPEED: Dict[str, float] = {"scream": 1.0, "excited": 1.08, "urgent": 1.09, "bright": 1.04, "talk": 1.0, "warm": 0.93, "low": 0.91, "grave": 0.88}
_PROFILE_TONE = {"hype": "excited", "build": "urgent", "calm": "talk", "somber": "low"}
VERSION = "t3"


def tone_name(profile: Any, hint: Any = None) -> str:
    n = str(hint.get("tone") or "").lower() if isinstance(hint, dict) else ""
    return n if n in TONES else _PROFILE_TONE[norm_profile(profile)]


def tone_for(profile: Any, hint: Any = None, speaker: str = "pbp") -> float:
    """-1 .. +1. Rounded, so the cache key is stable."""
    energy, _, _ = _hint(hint)
    usual = {"hype": 0.95, "build": 0.72, "calm": 0.42, "somber": 0.30}[norm_profile(profile)]
    t = TONES[tone_name(profile, hint)] + 0.45 * (energy - usual)
    if speaker == "color":                    # the analyst never goes as high as the man calling the play
        t = min(0.42, t * 0.8 - 0.04)
    elif speaker == "pa":
        t = -0.35
    return round(min(0.85, max(-0.7, t)), 2)


def priority_for(profile: Any, hint: Any = None, text: str = "", lang: str = "en",
                 speaker: str = "pbp") -> int:
    """Higher = synthesised first, dropped last. Goal calls > hype > build > somber > calm > colour."""
    p = norm_profile(profile)
    energy, _, _ = _hint(hint)
    base = {"hype": 80, "build": 60, "somber": 50, "calm": 30}[p]
    if p == "hype" and detect_call(text, lang)[0]:
        base = 100
    if speaker == "color":
        base -= 5
    return int(base + round(energy * 10))


# --------------------------------------------------------------------------
# text cleanup

_EMOJI_RE = re.compile(
    "[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0001F900-\U0001F9FF️‍]+")
_WS_RE = re.compile(r"\s+")


def clean_text(text: Any, limit: int = 600) -> str:
    s = unicodedata.normalize("NFC", str(text or ""))
    s = _EMOJI_RE.sub(" ", s)
    s = (s.replace("—", ", ").replace("–", ", ").replace(" - ", ", ")
          .replace("“", "").replace("”", "").replace("„", "")
          .replace("«", "").replace("»", "").replace('"', "")
          .replace("’", "'").replace("‘", "'").replace("…", "..."))
    s = re.sub(r"!{2,}", "!", s)
    s = re.sub(r"\?{2,}", "?", s)
    s = re.sub(r"\.{4,}", "...", s)
    s = re.sub(r"\s+([,;:])", r"\1", s)
    s = re.sub(r"([!?.])\s*,", r"\1", s)
    s = _WS_RE.sub(" ", s).strip()
    # Shouty words (GOAL, SCORES) read fine lower-cased; keep short acronyms (PP, NHL).
    s = re.sub(r"\b([A-ZÄÖÅÜÉÈ]{5,})\b", lambda m: m.group(1).capitalize(), s)
    return s[:limit]


# --------------------------------------------------------------------------
# goal-call detection and segment planning

CALL_WORDS: Dict[str, str] = {
    "en": r"(?:(?:he|she)\s+)?scores|goal|score|what a goal|it'?s in|in the net|he shoots,? he scores",
    "fr": r"but|il marque|elle marque|et le but|quel but",
    "es": r"g[oó]+l|anota|qu[eé] gol|golazo",
    "de": r"to+r|was f[üu]r ein tor",
    "sv": r"m[åa]+l|vilket m[åa]l",
    "it": r"go+l|rete",
    "pt": r"go+l|gola[cç]o",
}
_LEAD = r"^\W*(?:(?:and|oh|y|et|und|och|e)\W+)?"


def _split_sentences(text: str) -> List[str]:
    # split after . ! ? (also French " !" spacing); keep the punctuation
    parts = re.split(r"(?<=[.!?])\s+(?=[^\s])", text)
    return [p.strip() for p in parts if p.strip()]


def detect_call(text: str, lang: str = "en") -> Tuple[bool, str, str]:
    """(is_call, call_part, rest). A goal call is a short leading exclamation
    ('Scores!', 'He scores!', 'But !', '¡Gol!', 'Tor!', 'Mål!')."""
    t = (text or "").strip()
    sents = _split_sentences(t)
    if not sents:
        return False, "", t
    first = sents[0]
    if not first.endswith("!") or len(first.split()) > 4:
        return False, "", t
    pat = CALL_WORDS.get((lang or "en")[:2], CALL_WORDS["en"])
    if re.match(_LEAD + r"(?:" + pat + r")\W*$", first, flags=re.IGNORECASE):
        # absorb directly repeated calls ("Scores! Scores!")
        call = [first]
        for s in sents[1:]:
            if s.endswith("!") and len(s.split()) <= 3 and re.match(_LEAD + r"(?:" + pat + r")\W*$", s, re.I):
                call.append(s)
            else:
                break
        rest = " ".join(sents[len(call):])
        return True, " ".join(call), rest
    return False, "", t


@dataclass
class Segment:
    text: str
    kind: str              # "call" | "sentence" | "clause"
    speed: float           # engine speed for this segment
    gain_db: float = 0.0   # relative gain applied before loudness normalisation
    pitch_st: float = 0.0  # semitone lift (rendered by resampling; adds brightness)
    pause_after_ms: int = 0
    tone: float = 0.0      # -1 low and mellow .. +1 screaming (the voice engine's own delivery, not a filter)


def _pause_ms(kind: str, profile: str, pace: str, seed: int) -> int:
    base = {"call": 110, "sentence": 170, "clause": 90}[kind]
    mul = {"fast": 0.80, "normal": 1.0, "slow": 1.25}[pace]
    mul *= {"hype": 0.85, "build": 0.95, "calm": 1.0, "somber": 1.25}[profile]
    jitter = 1.0 + (((seed % 21) - 10) / 100.0)            # deterministic +-10 %
    return int(min(260, max(60, base * mul * jitter)))


def plan_segments(text: str, lang: str = "en", profile: Any = "calm", hint: Any = None,
                  speaker: str = "pbp", speed: Optional[float] = None) -> List[Segment]:
    """Split a line into synthesis segments with tone, speed and gain.

    Plain talk is read in one breath: cutting it up is what makes a voice sound choppy. Only an excited line is
    taken apart, sentence by sentence, because the tone moves: the goal call is screamed and what follows comes
    back down to earth, and a build-up climbs.
    """
    prof = norm_profile(profile)
    energy, pace, _ = _hint(hint)
    s0 = float(speed) if speed else speed_for(prof, hint, speaker)
    seed = int(hashlib.md5(text.encode("utf-8")).hexdigest()[:8], 16)
    out: List[Segment] = []

    is_call, call, rest = detect_call(text, lang) if speaker == "pbp" else (False, "", text)
    tone = tone_for(prof, hint, speaker) + ((seed // 21) % 9 - 4) * 0.015      # never twice exactly the same
    if is_call and prof in ("hype", "build"):
        top = max(tone, TONES["scream"])
        out.append(Segment(call, "call", speed=round(max(0.94, s0 - 0.12), 2), gain_db=2.5 + 1.5 * energy,
                           pause_after_ms=_pause_ms("call", prof, pace, seed), tone=round(top, 2)))
        tone = max(tone, 0.52)
    else:
        rest = text

    sentences = _split_sentences(rest)
    if prof in ("calm", "somber") or len(sentences) < 2:
        joined: List[str] = []                     # one breath, up to what the engine reads in one go
        for sent in sentences:
            if joined and len(joined[-1]) + len(sent) < 330:
                joined[-1] += " " + sent
            else:
                joined.append(sent)
        sentences = joined
    for i, sent in enumerate(sentences):
        if prof == "hype":
            tn, sp = tone - 0.13 * i, max(1.0, s0 - 0.015 * i)       # excitement comes down
        elif prof == "build":
            tn, sp = tone + 0.09 * i, min(1.2, s0 + 0.01 * i)         # tension climbs
        else:
            tn, sp = tone, s0
        out.append(Segment(sent, "sentence", speed=round(sp, 2), gain_db=round(1.5 * max(0.0, tn), 1),
                           pause_after_ms=_pause_ms("sentence", prof, pace, seed + i * 7), tone=round(min(0.85, max(-0.7, tn)), 2)))
    if out:
        out[-1].pause_after_ms = 0
    return out


# --------------------------------------------------------------------------
# pronunciation overrides (C10)

_HERE = os.path.dirname(os.path.abspath(__file__))
PRON_FILE = os.environ.get("NHL_TTS_PRONUNCIATIONS") or os.path.join(_HERE, "pronunciations.json")
_pron_lock = threading.Lock()
_pron: Dict[str, Any] = {"mtime": None, "table": {}, "version": "0"}

# Character fallbacks for *English* commentary when a name has letters the English
# phonemiser guesses badly. Only applied inside words that contain such letters.
_EN_CHAR_FALLBACK = [
    ("ö", "er"), ("ø", "er"), ("ä", "eh"), ("æ", "eh"), ("å", "oh"), ("ü", "ew"),
    ("č", "ch"), ("ć", "ch"), ("š", "sh"), ("ś", "sh"), ("ž", "zh"), ("ż", "zh"), ("ř", "rzh"),
    ("ň", "n"), ("ń", "n"), ("ľ", "l"), ("ł", "w"), ("ď", "d"), ("ť", "t"), ("ě", "yeh"),
    ("é", "ay"), ("è", "eh"), ("ê", "eh"), ("ë", "eh"), ("á", "ah"), ("à", "ah"), ("â", "ah"),
    ("í", "ee"), ("ï", "ee"), ("î", "ee"), ("ó", "oh"), ("ô", "oh"), ("ú", "oo"), ("ů", "oo"),
    ("ý", "ee"), ("ç", "s"),
]
_DIACRITIC_WORD = re.compile(r"\b\w*[öøäæåüčćšśžżřňńľłďťěéèêëáàâíïîóôúůýç]\w*\b", re.IGNORECASE)


# Names nobody has spelled out (most generated ones): Finnish and Slavic names follow plain rules, so read them that way
# instead of as English words. Stress goes on the first syllable (Finnish) or the one before the ending (Slavic).
_FIN = re.compile(r"^[A-ZÄÖ][a-zäöå]{2,}(?:nen|mäki|maki|järvi|jarvi|niemi|koski|vuori|lahti|ranta)$")
_SLAV = re.compile(r"^[A-Z][a-z]{2,}(?:ov|ev|yov|enko|sky|skiy|skii|chuk|yuk|ovich|evich)$")
_NOT_NAMES = {"Husky", "Risky", "Whisky", "Dusky", "Frisky", "Pesky", "Nemesky"}
_FIN_UNITS = [("aa", "ɑː"), ("ää", "æ"), ("ee", "eɪ"), ("ii", "iː"), ("oo", "oʊ"), ("uu", "uː"), ("yy", "uː"), ("ai", "aɪ"), ("äi", "aɪ"), ("ei", "eɪ"), ("oi", "ɔɪ"),
              ("au", "aʊ"), ("ou", "oʊ"), ("uo", "wɔː"), ("ie", "iɛ"), ("a", "ɑː"), ("ä", "æ"), ("e", "ɛ"), ("i", "ɪ"), ("o", "ɔː"), ("u", "ʊ"), ("y", "uː"), ("ö", "ɜː"), ("å", "oʊ")]
_SLAV_UNITS = [("yo", "jɔː"), ("ya", "jɑː"), ("yu", "juː"), ("ye", "jɛ"), ("ay", "aɪ"), ("ai", "aɪ"), ("ey", "eɪ"), ("ei", "eɪ"), ("oy", "ɔɪ"), ("oi", "ɔɪ"),
               ("a", "ɑː"), ("e", "ɛ"), ("i", "iː"), ("o", "oʊ"), ("u", "uː"), ("y", "ɪ")]
_CONS = [("shch", "ʃtʃ"), ("zh", "ʒ"), ("kh", "k"), ("ch", "tʃ"), ("sh", "ʃ"), ("ts", "ts"), ("ck", "k"), ("nk", "ŋk"), ("ng", "ŋ"), ("j", "j"), ("g", "ɡ"), ("r", "ɹ"), ("y", "j"), ("x", "ks"), ("c", "k"), ("q", "k")]
_SLAV_END = [("ovich", "ˈoʊvɪtʃ", 0), ("evich", "ˈɛvɪtʃ", 0), ("enko", "ˈɛŋkoʊ", 0), ("skiy", "ski", 1), ("skii", "ski", 1), ("sky", "ski", 1), ("chuk", "tʃʊk", 1), ("yuk", "jʊk", 1),
             ("yov", "jˈɔːv", 0), ("ov", "ɑːv", 1), ("ev", "ɛv", 1)]


def _units(w: str, table: List[Tuple[str, str]], one: bool) -> List[Tuple[bool, str]]:
    out, i = [], 0
    while i < len(w):
        for a, b in table:
            if w.startswith(a, i):
                out.append((True, b))
                i += len(a)
                break
        else:
            for a, b in _CONS:
                if w.startswith(a, i):
                    out.append((False, b))
                    i += len(a)
                    break
            else:
                if not (one and i and w[i] == w[i - 1]):
                    out.append((False, w[i]))
                i += 1
    return out


def guess_ipa(word: str) -> Optional[str]:
    """Phonemes for a Finnish or Slavic surname that is not in the table, or None."""
    if word in _NOT_NAMES:
        return None
    w = word.lower()
    if _FIN.match(word):
        u = _units(w, _FIN_UNITS, True)
        k = next(i for i, x in enumerate(u) if x[0])
        return "".join(("ˈ" if i == k else "") + x[1] for i, x in enumerate(u))
    if _SLAV.match(word):
        end, say, stress = next(e for e in _SLAV_END if w.endswith(e[0]))
        u = _units(w[:-len(end)], _SLAV_UNITS, True)
        vowels = [i for i, x in enumerate(u) if x[0]]
        k = vowels[-1] if stress and vowels else -1
        return "".join(("ˈ" if i == k else "") + x[1] for i, x in enumerate(u)) + say
    return None


_WORD = re.compile(r"(?<!\w)([A-ZÄÖÅ][a-zäöå]{4,})('s)?(?!\w)")


def _load_pron() -> Dict[str, Any]:
    with _pron_lock:
        try:
            mtime = os.path.getmtime(PRON_FILE)
        except OSError:
            mtime = None
        if mtime != _pron["mtime"]:
            table: Dict[str, Any] = {}
            raw = b""
            if mtime is not None:
                try:
                    with open(PRON_FILE, "rb") as fh:
                        raw = fh.read()
                    data = json.loads(raw.decode("utf-8"))
                    table = {k: v for k, v in data.items() if not k.startswith("_")}
                except Exception:
                    table = {}
            _pron.update(mtime=mtime, table=table,
                         version=hashlib.sha1(raw).hexdigest()[:8] if raw else "0")
        return _pron


def pron_version() -> str:
    return _load_pron()["version"]


def _entry_for(entry: Any, lang: str) -> Tuple[Optional[str], Optional[str]]:
    """(say, ipa) for one override entry; entries may be a string (English respelling),
    or {"say": .., "ipa": .., "langs": [..]} or {"en": {...}, "fr": {...}}."""
    if isinstance(entry, str):
        return (entry, None) if lang == "en" else (None, None)
    if not isinstance(entry, dict):
        return None, None
    if lang in entry and isinstance(entry[lang], (dict, str)):
        return _entry_for(entry[lang], lang) if isinstance(entry[lang], dict) else (entry[lang], None)
    langs = entry.get("langs") or ["en"]
    if lang not in langs:
        return None, None
    return entry.get("say"), entry.get("ipa")


def apply_pronunciations(text: str, lang: str = "en", allow_ipa: bool = True) -> List[Tuple[str, str]]:
    """Apply the override table. Returns parts [("text", s) | ("ipa", s)].
    Engines that cannot take phonemes get the "say" respelling instead of IPA."""
    lang = (lang or "en")[:2]
    table = _load_pron()["table"]
    parts: List[Tuple[str, str]] = [("text", text)]
    if table:
        names = sorted(table.keys(), key=len, reverse=True)
        rx = re.compile(r"(?<!\w)(" + "|".join(re.escape(n) for n in names) + r")(?:'s)?(?!\w)")
        new_parts: List[Tuple[str, str]] = []
        pos = 0
        for m in rx.finditer(text):
            name = m.group(1)
            say, ipa = _entry_for(table.get(name), lang)
            if not say and not ipa:
                continue
            new_parts.append(("text", text[pos:m.start()]))
            poss = m.group(0)[len(name):]               # "'s"
            if ipa and allow_ipa:
                new_parts.append(("ipa", ipa + ("z" if poss else "")))
            else:
                new_parts.append(("text", (say or name) + poss))
            pos = m.end()
        new_parts.append(("text", text[pos:]))
        parts = new_parts
    if lang == "en" and allow_ipa:
        more: List[Tuple[str, str]] = []
        for k, s in parts:
            pos = 0
            for m in _WORD.finditer(s) if k == "text" else ():
                g = guess_ipa(m.group(1))
                if g:
                    more += [("text", s[pos:m.start()]), ("ipa", g + ("z" if m.group(2) else ""))]
                    pos = m.end()
            more.append((k, s[pos:]))
        parts = more
    if lang == "en":
        def fb(m: "re.Match[str]") -> str:
            w = m.group(0)
            out = w
            for a, b in _EN_CHAR_FALLBACK:
                out = out.replace(a, b).replace(a.upper(), b.capitalize())
            return out
        parts = [(k, _DIACRITIC_WORD.sub(fb, s) if k == "text" else s) for k, s in parts]
    # merge adjacent text parts and drop empties
    merged: List[Tuple[str, str]] = []
    for k, s in parts:
        if not s:
            continue
        if merged and merged[-1][0] == k == "text":
            merged[-1] = ("text", merged[-1][1] + s)
        else:
            merged.append((k, s))
    return merged or [("text", text)]


def parts_to_text(parts: List[Tuple[str, str]]) -> str:
    return "".join(s for _, s in parts)
