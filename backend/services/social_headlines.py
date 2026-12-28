"""Front-page headlines for social posts, worked out from what the post already carries.

Every feed post gets ``headline`` (a newspaper line), ``deck`` (the rest) and ``section``. Nothing is invented:
scores come from the attached box, names and terms from the attached card, everything else from the text itself.
"""
from __future__ import annotations

import re
import zlib
from typing import Any, Dict, List

SECTION = {"game": "Games", "trade": "Trades", "rumor": "Rumours", "player": "Players", "injury": "Injuries", "signing": "Signings", "analytics": "Numbers", "news": "News", "standings": "Standings"}

_WIN = {
    "blowout": ["{w} run over {l}, {s}", "{w} flatten {l}, {s}", "{w} hang {ws} on {l}", "No contest: {w} {ws}, {l} {ls}", "{l} never had a chance against {w}", "{w} make it look easy, {s}", "{w} hand {l} a long night"],
    "shutout": ["{w} blank {l}, {s}", "{l} shut out by {w}", "{w} slam the door on {l}, {s}", "Nothing doing for {l} against {w}", "{w} leave {l} with nothing, {s}"],
    "extra": ["{w} beat {l} in overtime, {s}", "{w} need extra time to sink {l}", "{w} steal it late from {l}, {s}", "Overtime belongs to {w}", "{l} fall to {w} in overtime"],
    "shootout": ["{w} win a shootout with {l}", "{w} outlast {l} in the shootout, {s}", "Shootout goes to {w}", "{l} lose it in the shootout"],
    "close": ["{w} edge {l}, {s}", "{w} hold off {l}, {s}", "{w} squeak past {l}", "One goal is enough for {w} against {l}", "{w} hang on to beat {l}, {s}", "{l} come up one short against {w}"],
    "plain": ["{w} beat {l}, {s}", "{w} handle {l}, {s}", "{w} take care of {l}, {s}", "{w} too much for {l}, {s}", "{l} fall to {w}, {s}", "{w} get past {l}, {s}"],
}
_SIGN = ["{n} signs for {t}", "{n} lands {t}", "Done deal: {n}, {t}", "{n} puts pen to paper: {t}"]
_LINE = {
    "hat_trick": ["Hat trick for {n}", "{n} scores three", "Hats off to {n}", "Three goals, one night, {n}"],
    "big_night": ["{n} runs the show", "Nobody could stop {n}", "{n} fills the scoresheet", "Big night for {n}"],
    "shutout": ["{n} shuts the door", "Nothing gets past {n}", "{n} pitches a shutout", "Perfect night for {n}"],
    "hot_streak": ["{n} can't be stopped", "{n} keeps on scoring", "The streak goes on for {n}", "{n} is on fire"],
    "slump": ["{n} has gone cold", "What's happened to {n}?", "{n} can't buy a point", "The drought drags on for {n}"],
    "xg_heist": ["They got away with one", "The numbers say they stole it", "Lucky or good?"],
}


def _pick(p: Dict[str, Any], rows: List[str]) -> str:
    return rows[zlib.crc32(f"{p.get('id')}|{str(p.get('text'))[:30]}".encode()) % len(rows)]


def _split(text: str) -> List[str]:
    """First sentence and the rest. Initials and decimals do not end a sentence."""
    t = re.sub(r"\s+", " ", str(text or "")).strip()
    for m in re.finditer(r"(?<![A-Z])(?<!\bvs)(?<!\bSt)(?<!\best)([.!?]+[\"”']?)\s+(?=[A-Z\"“$(\d])", t):
        if m.end(1) >= 12 and t[:m.end(1)].count('"') % 2 == 0:  # never inside a quote
            return [t[:m.end(1)], t[m.end():]]
    return [t, ""]


def _clean(line: str) -> str:
    line = re.sub(r"^(BREAKING|TRADE|SIGNED|FINAL(?: \((?:OT|SO)\))?|HAT TRICK|INJURY|UPDATE|JUST IN)\s*[:|]\s*", "", line.strip(), flags=re.I)
    line = re.sub(r"[.\s]+$", "", line)
    return line[:1].upper() + line[1:]


def _short(line: str, n: int = 96) -> str:
    if len(line) <= n:
        return line
    cut = re.split(r"[;,:]\s", line)[0]
    return cut if 18 <= len(cut) <= n else line[:n].rsplit(" ", 1)[0] + "…"


def add_headline(p: Dict[str, Any], teams: Dict[str, Dict[str, Any]], names: Dict[str, str]) -> Dict[str, Any]:
    """Fill ``headline``, ``deck`` and ``section`` on a public copy of a post."""
    kind, text, att = str(p.get("kind") or ""), str(p.get("text") or ""), p.get("attach") or {}
    p["section"] = SECTION.get(str(p.get("cat") or ""), str(p.get("cat") or "News").replace("_", " ").capitalize())
    nick = lambda side: str((teams.get(str((att.get(side) or {}).get("id") or "")) or {}).get("nick") or (att.get(side) or {}).get("abbr") or "")  # noqa: E731
    name = str(p.get("player_name") or att.get("name") or "")
    head, deck = "", text
    if kind == "final" and att.get("type") == "score":
        h, a = att.get("home") or {}, att.get("away") or {}
        hs, as_ = int(h.get("score") or 0), int(a.get("score") or 0)
        w, l, ws, ls = (nick("home"), nick("away"), hs, as_) if hs > as_ else (nick("away"), nick("home"), as_, hs)
        status = str(att.get("status") or "").upper()
        key = "shootout" if "SO" in status else "extra" if "OT" in status else "shutout" if ls == 0 else "blowout" if ws - ls >= 4 else "close" if ws - ls == 1 else "plain"
        head = _pick(p, _WIN[key]).format(w=w, l=l, ws=ws, ls=ls, s=f"{ws}-{ls}")
        deck = _split(text)[1]
    elif att.get("type") == "contract" and name and att.get("aav"):
        yrs = int(att.get("years") or 0)
        head = _pick(p, _SIGN).format(n=name, t=f"{yrs} year{'s' if yrs != 1 else ''} at ${float(att['aav']):.1f}M")
    elif kind in _LINE and (name or kind == "xg_heist"):
        head = _pick(p, _LINE[kind]).format(n=name)
    if not head:
        first, deck = _split(text)
        head = _short(_clean(first))
        if head.endswith("…"):
            deck = text
    head = re.sub(r"^[A-Z]{2,3} injury update:\s*", "", head)
    head = re.sub(r"\s*\(est\. (\d+) games?\)", lambda m: f", about {m.group(1)} game{'' if m.group(1) == '1' else 's'}", head)
    # Newspapers write Senators, not OTT.
    head = re.sub(r"\b[A-Z]{3}\b", lambda m: names.get(m.group(0), m.group(0)), head)
    p["headline"], p["deck"] = head, "" if _clean(deck).lower() == head.lower() else deck.strip()
    return p


# ----------------------------------------------------------------- trade wording
def join(bits: List[str]) -> str:
    return bits[0] if len(bits) == 1 else f"{', '.join(bits[:-1])} and {bits[-1]}" if bits else "nothing"


def pick_words(n: int) -> str:
    return "" if n <= 0 else "a draft pick" if n == 1 else f"{n} draft picks"


def trade_line(rows: List[Dict[str, Any]]) -> str:
    """``rows`` (best haul first): {club, got: [names], picks: n}. "The Sharks get Brady Tkachuk and a draft pick. The Leafs get …" """
    out = []
    for r in rows:
        bits = list(r["got"]) + ([pick_words(r["picks"])] if r["picks"] else [])
        out.append(f"The {r['club']} get {join(bits)}" if bits else f"The {r['club']} get cap space")
    return ". ".join(out) + "."


def trade_title(rows: List[Dict[str, Any]], best: str) -> str:
    """The forum title: who got the big name, and what it cost."""
    win = next((r for r in rows if best and best in r["got"]), rows[0])
    rest = [b for r in rows if r is not win for b in r["got"][:3]] + ([pick_words(sum(r["picks"] for r in rows if r is not win))] if sum(r["picks"] for r in rows if r is not win) else [])
    haul = [best] + [x for x in win["got"] if x != best][:1] if best else win["got"][:2] or [pick_words(win["picks"])]
    return f"The {win['club']} trade for {join([b for b in haul if b])}" + (f". Going back: {join(rest)}" if rest else "")
