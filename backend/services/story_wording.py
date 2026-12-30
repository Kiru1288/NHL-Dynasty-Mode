"""The everyday news said more than one way, and kept to news worth reading.

Hat tricks, hot runs, losing skids and injuries come round all season. Each had one fixed
headline, and every injury to every club's fourth-liner was a story. Here a headline takes
the wording that has gone unused the longest, and other clubs' small injuries go to the wire.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

STAR_OVR = 84.0

WORDINGS: Dict[str, Tuple[str, List[str]]] = {
    "hat_trick": (r"^(?P<n>.+?) records a hat trick$", [
        "{n} records a hat trick", "Three for {n}: hats everywhere", "{n} fills his boots with a hat trick",
        "Hats on the ice for {n}", "{n} takes three pucks home", "A hat trick and a grin from {n}", "Nobody could stop {n}: hat trick",
        "{n} scores once, twice and again", "{n}'s big night ends in a hat trick", "The cleaners curse {n}: hat trick",
        "{n} helps himself to three", "Three shots to remember from {n}"]),
    "rolling_hot": (r"^(?P<n>.+?) is rolling over his last (?P<g>\d+)$", [
        "{n} is rolling over his last {g}", "Everything {n} touches goes in", "{n} is the hottest hand around",
        "Good luck stopping {n} right now", "{n} has been unplayable for {g} games", "{n} is having the time of his life",
        "Whatever {n} is eating, order more", "{n} cannot put a foot wrong", "The puck keeps finding {n}", "{n} is on a tear",
        "{g} games, one very happy {n}", "{n} is making it look easy"]),
    "rolling_cold": (r"^(?P<n>.+?)'s last (?P<g>\d+) have gone cold$", [
        "{n}'s last {g} have gone cold", "{n} cannot get anything going", "The goals have dried up for {n}", "A quiet {g} games from {n}",
        "{n} is searching", "Nothing is falling for {n}", "Has anybody seen {n}?", "{n} needs a bounce", "{g} games to forget for {n}",
        "{n} is fighting it"]),
    "cold_streak_team": (r"^(?P<n>.+?) on a (?P<g>\d+)-game skid(?P<r> \(.+\))?$", [
        "{n} on a {g}-game skid{r}", "{g} straight losses for the {n}{r}", "The {n} cannot stop the bleeding{r}", "{g} and counting: {n} keep losing{r}",
        "It is getting ugly for the {n}{r}", "The {n} have forgotten how to win{r}", "Another one gets away from the {n}{r}",
        "{n} skid reaches {g}{r}", "Nobody is smiling at the {n}'s rink{r}", "The {n} are going the wrong way{r}"]),
    "hot_streak_team": (r"^(?P<n>.+?) riding a (?P<g>\d+)-game win streak(?P<r> \(.+\))?$", [
        "{n} riding a {g}-game win streak{r}", "{g} in a row for the {n}{r}", "Nobody wants to play the {n}{r}", "The {n} keep finding a way{r}",
        "{n} make it {g} straight{r}", "The {n} are rolling{r}", "Who can stop the {n}?{r}", "{g} up, {g} down for the {n}{r}",
        "The {n} have forgotten how to lose{r}"]),
    "injury": (r"^(?P<n>.+?) sidelined$", [
        "{n} sidelined", "{n} is hurt", "{n} goes down", "Bad news on {n}", "{n} will miss time", "The trainers have {n}",
        "{n} heads for the treatment room", "An injury stops {n}", "{n} limps out of the lineup"]),
}


def _star(session: Any, pid: str) -> bool:
    ent = (getattr(session, "universe_players", None) or {}).get(pid) or {}
    try:
        return float(ent.get("overall") or 0) >= STAR_OVR
    except (TypeError, ValueError):
        return False


def small_news(session: Any, ev: Dict[str, Any]) -> bool:
    """Another club's ordinary injury: true, but not a story."""
    if str(ev.get("type") or "") != "injury":
        return False
    tid = str(ev.get("team_id") or "")
    if not tid or tid == str(getattr(session, "user_team_id", "") or ""):
        return False
    return not _star(session, str(ev.get("player_id") or ""))


def freshen(session: Any, ev: Dict[str, Any]) -> None:
    """Give a routine headline the wording that has rested the longest."""
    head = str(ev.get("headline") or "")
    for kind, (pattern, ways) in WORDINGS.items():
        m = re.match(pattern, head)
        if not m:
            continue
        book = getattr(session, "_wording_turn", None)
        if not isinstance(book, dict):
            book = {}
            session._wording_turn = book
        turn = int(book.get(kind, 0))
        book[kind] = turn + 1
        said = ways[(turn * 5 + turn // len(ways)) % len(ways)] if len(ways) % 5 else ways[(turn * 3 + turn // len(ways)) % len(ways)]
        parts = {k: v or "" for k, v in m.groupdict().items()}
        ev["headline"] = said.format(**parts)
        if ev.get("title") == head:
            ev["title"] = ev["headline"]
        return
