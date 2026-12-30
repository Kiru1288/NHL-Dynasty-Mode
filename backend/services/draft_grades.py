"""How a draft class is graded.

Four parts, each measured against the other 31 clubs on what the club could really do with
the picks it had:

- Talent: what you got, against what players taken around the same pick usually were.
- Value: where the public board had them, against where you took them. A lottery pick
  counts for far more than a seventh-rounder.
- Needs: how many of the club's real holes you filled.
- Safety: how sure the scouts were.

The letter, the score and the league rank all come from the same number, so a class that
missed the board cannot be an A.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

PARTS = (("talent", "Talent", 0.40), ("value", "Value", 0.35), ("needs", "Needs", 0.15), ("safety", "Safety", 0.10))
LETTERS = ((92, "A+"), (87, "A"), (83, "A-"), (79, "B+"), (75, "B"), (71, "B-"), (67, "C+"), (63, "C"), (59, "C-"), (52, "D"), (0, "F"))
MIDDLE, SPREAD = 75.0, 9.0  # an average class is a B, and one club in six gets an A of some kind
FITS = {
    "Franchise Center": ("C",), "Center Depth": ("C",),
    "Top-Six Winger": ("LW", "RW", "W"), "Wing Depth": ("LW", "RW", "W"),
    "Goalie Pipeline": ("G",),
}
SURE = {"low": 1.0, "medium": 0.5, "high": 0.0}


def letter(score: float) -> str:
    return next(lab for cut, lab in LETTERS if score >= cut)


def slot_worth(n: float) -> float:
    """What a place in the draft is worth. First overall 100, 15th 50, 32nd 32, 100th 13."""
    return 100.0 / (1.0 + (max(1.0, float(n)) - 1.0) / 14.0)


def _num(v: Any) -> Optional[float]:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def talent_of(row: Dict[str, Any]) -> Optional[float]:
    pot = _num(row.get("drafted_potential"))
    pot = pot if pot is not None else _num(row.get("ceiling_grade"))
    ovr = _num(row.get("drafted_overall"))
    if pot is None:
        return None
    return 0.7 * pot + 0.3 * (ovr if ovr is not None else pot - 18.0)


def _slot(row: Dict[str, Any]) -> int:
    return int(_num(row.get("overall_pick")) or 0) or 224


def _rank(row: Dict[str, Any]) -> int:
    return int(_num(row.get("public_rank_at_pick")) or _num(row.get("final_rank")) or _slot(row))


def usual_talent(results: Sequence[Dict[str, Any]]) -> Callable[[int], float]:
    """What a pick around here brought this year. Wider window the later the pick."""
    known = [(_slot(r), t) for r in results for t in (talent_of(r),) if t is not None]

    def at(slot: int) -> float:
        if not known:
            return 0.0
        reach = 5.0 + slot / 8.0
        total = weight = 0.0
        for s, t in known:
            w = max(0.0, 1.0 - abs(s - slot) / reach)
            total += w * t
            weight += w
        return total / weight if weight else sum(t for _, t in known) / len(known)

    return at


def _fills(category: str, row: Dict[str, Any], right_d: Callable[[Dict[str, Any]], bool]) -> Optional[bool]:
    """None when one pick cannot answer that need (a young NHL roster, say)."""
    if category == "Right-Shot Defense":
        return bool(right_d(row))
    if category in FITS:
        return str(row.get("position") or "").upper() in FITS[category]
    if category == "High-Upside Swing":
        return (_num(row.get("drafted_potential")) or 0) >= 90
    return None


def _raw(picks: Sequence[Dict[str, Any]], needs: Sequence[str], usual: Callable[[int], float],
         right_d: Callable[[Dict[str, Any]], bool]) -> Dict[str, float]:
    worth = sum(slot_worth(_slot(p)) for p in picks) or 1.0
    value = sum(slot_worth(_rank(p)) - slot_worth(_slot(p)) for p in picks) / worth
    got = top = 0.0
    for p in picks:
        t = talent_of(p)
        if t is not None:
            w = slot_worth(_slot(p)) ** 0.5
            got += w * (t - usual(_slot(p)))
            top += w
    asked = [c for c in needs if any(_fills(c, p, right_d) is not None for p in picks)][: max(1, len(picks))]
    filled = sum(any(_fills(c, p, right_d) for p in picks) for c in asked)
    sure = [SURE.get(str(p.get("risk_score") or p.get("risk") or "").lower(), 0.5) for p in picks]
    return {
        "talent": got / top if top else 0.0,
        "value": value,
        "needs": filled / len(asked) if asked else 0.5,
        "safety": sum(sure) / len(sure) if sure else 0.5,
    }


def _spread(values: Sequence[float]) -> Tuple[float, float]:
    mean = sum(values) / max(1, len(values))
    sd = (sum((v - mean) ** 2 for v in values) / max(1, len(values))) ** 0.5
    return mean, sd


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


class DraftGrades:
    def __init__(self, results: Sequence[Dict[str, Any]], needs: Dict[str, List[str]],
                 right_d: Callable[[Dict[str, Any]], bool]) -> None:
        self.results = sorted(results, key=_slot)
        self.needs = needs
        self.right_d = right_d
        self.usual = usual_talent(self.results)
        self.clubs: Dict[str, List[Dict[str, Any]]] = {}
        for r in self.results:
            self.clubs.setdefault(str(r.get("team_id")), []).append(r)
        self.raw = {t: self._parts(t, p) for t, p in self.clubs.items()}
        self.scale = {k: _spread([r[k] for r in self.raw.values()]) for k, _, _ in PARTS}
        self.total = _spread([self._sum(r, len(self.clubs[t])) for t, r in self.raw.items()])
        off = [t - self.usual(_slot(r)) for r in self.results for t in (talent_of(r),) if t is not None]
        self.pick_sd = max(1.0, _spread(off)[1]) if off else 1.0
        order = sorted(self.clubs, key=lambda t: -self.score(t))
        self.rank = {t: i + 1 for i, t in enumerate(order)}

    def _parts(self, team: str, picks: Sequence[Dict[str, Any]]) -> Dict[str, float]:
        return _raw(picks, self.needs.get(team) or [], self.usual, self.right_d)

    def _z(self, key: str, raw: float) -> float:
        mean, sd = self.scale[key]
        return _clamp((raw - mean) / sd, -2.6, 2.6) if sd > 1e-6 else 0.0

    def _sum(self, raw: Dict[str, float], n: int) -> float:
        # One or two picks is a small class to judge: it is pulled toward the middle.
        return sum(w * self._z(k, raw[k]) for k, _, w in PARTS) * n / (n + 1.0)

    def _score(self, raw: Dict[str, float], n: int) -> float:
        mean, sd = self.total
        return _clamp(MIDDLE + SPREAD * ((self._sum(raw, n) - mean) / sd if sd > 1e-6 else 0.0), 40.0, 99.0)

    def score(self, team: str) -> float:
        return self._score(self.raw[team], len(self.clubs[team]))

    def pick(self, row: Dict[str, Any]) -> Dict[str, Any]:
        slot, rank = _slot(row), _rank(row)
        t = talent_of(row)
        up = (t - self.usual(slot)) / self.pick_sd if t is not None else 0.0
        val = (slot_worth(rank) - slot_worth(slot)) / (0.40 * slot_worth(slot))
        score = _clamp(MIDDLE + SPREAD * (0.65 * _clamp(up, -2.2, 2.2) + 0.45 * _clamp(val, -2.0, 2.0)), 40.0, 99.0)
        bits = ["better than a pick here usually brings" if up >= 0.5 else
                "less than a pick here usually brings" if up <= -0.5 else "about what a pick here usually brings"]
        gap = slot - rank
        if gap >= 5:
            bits.append(f"ranked {rank}, so he fell {gap} spots")
        elif gap <= -5:
            bits.append(f"ranked {rank}, so he went {-gap} spots early")
        else:
            bits.append(f"ranked {rank}, right where he went")
        return {"letter": letter(round(score)), "score": int(round(score)), "why": f"{bits[0].capitalize()}. {bits[1].capitalize()}."}

    def instead(self, row: Dict[str, Any], limit: int = 4) -> List[Dict[str, Any]]:
        """Who was still there, and what the class would have been graded with him in it."""
        team, slot = str(row.get("team_id")), _slot(row)
        mine = self.clubs.get(team) or []
        later = [r for r in self.results if _slot(r) > slot and str(r.get("team_id")) != team]
        next_mine = min((_slot(p) for p in mine if _slot(p) > slot), default=slot + 32)
        near = [r for r in later if _slot(r) <= max(slot + 6, min(next_mine, slot + 32))]
        best = sorted(near, key=lambda r: -(talent_of(r) or 0))[:limit - 1]
        for r in near:  # and whoever went next
            if len(best) >= limit:
                break
            if r not in best:
                best.append(r)
        base = self.score(team)
        out = []
        for r in best:
            swap = [{**r, "overall_pick": slot} if p is row else p for p in mine]
            new = self._score(self._parts(team, swap), len(swap))
            out.append({"prospect_id": r.get("prospect_id"), "name": r.get("prospect_name"), "position": r.get("position"),
                        "overall": r.get("drafted_overall"), "potential": r.get("drafted_potential"), "rank": _rank(r),
                        "taken": _slot(r), "team_id": r.get("team_id"), "team_name": r.get("team_name"),
                        "score": int(round(new)), "letter": letter(round(new)), "change": int(round(new)) - int(round(base))})
        return sorted(out, key=lambda r: -r["score"])

    def _note(self, key: str, team: str) -> str:
        picks = self.clubs[team]
        if key == "talent":
            top = max(picks, key=lambda p: (talent_of(p) or 0) - self.usual(_slot(p)))
            low = min(picks, key=lambda p: (talent_of(p) or 0) - self.usual(_slot(p)))
            if self._z(key, self.raw[team][key]) >= 0 or top is low:
                return f"Led by {top.get('prospect_name')} at {_slot(top)}: {top.get('drafted_potential') or '?'} potential."
            return f"{low.get('prospect_name')} at {_slot(low)} is short of what that pick usually brings."
        if key == "value":
            top = max(picks, key=lambda p: slot_worth(_rank(p)) - slot_worth(_slot(p)))
            low = min(picks, key=lambda p: slot_worth(_rank(p)) - slot_worth(_slot(p)))
            if self._z(key, self.raw[team][key]) >= 0 and _slot(top) > _rank(top):
                return f"{top.get('prospect_name')} was ranked {_rank(top)} and you got him at {_slot(top)}."
            if _rank(low) > _slot(low):
                return f"{low.get('prospect_name')} was ranked {_rank(low)} and you took him at {_slot(low)}."
            return "Most picks went close to where the board had them."
        if key == "needs":
            asked = [c for c in self.needs.get(team) or [] if any(_fills(c, p, self.right_d) is not None for p in picks)]
            done = [c for c in asked if any(_fills(c, p, self.right_d) for p in picks)]
            left = [c for c in asked if c not in done]
            if not asked:
                return "No hole a draft pick could fill."
            return ". ".join(x for x in ("Filled: " + ", ".join(done).lower() if done else "", "Still open: " + ", ".join(left).lower() if left else "") if x) + "."
        safe = sum(SURE.get(str(p.get("risk_score") or p.get("risk") or "").lower()) == 1.0 for p in picks)
        risky = sum(SURE.get(str(p.get("risk_score") or p.get("risk") or "").lower()) == 0.0 for p in picks)
        return f"{safe} safe pick{'' if safe == 1 else 's'}, {risky} risky."

    def card(self, team: str) -> Dict[str, Any]:
        score, raw = self.score(team), self.raw[team]
        parts = []
        for key, label, weight in PARTS:
            s = _clamp(MIDDLE + SPREAD * self._z(key, raw[key]), 40.0, 99.0)
            parts.append({"key": key, "label": label, "weight": int(round(weight * 100)), "value": int(round(s)),
                          "letter": letter(round(s)), "note": self._note(key, team)})
        return {"team_id": team, "team_name": self.clubs[team][0].get("team_name"), "score": int(round(score)),
                "letter": letter(round(score)), "rank": self.rank[team], "picks": len(self.clubs[team]), "parts": parts}

    def headline(self, team: str) -> str:
        c = self.card(team)
        rows = sorted(c["parts"], key=lambda p: -p["value"])
        good, bad = rows[0], rows[-1]
        words = {"talent": ("you got more talent than these picks usually bring", "the players are short of what these picks usually bring"),
                 "value": ("players kept falling to you", "you took players early"),
                 "needs": ("you filled the holes you had", "the holes you had are still there"),
                 "safety": ("the scouts are sure about most of them", "there is a lot of risk in it")}
        start = {"A": "A great class", "B": "A solid class", "C": "An average class", "D": "A weak class", "F": "A poor class"}[c["letter"][0]]
        up, down = words[good["key"]][0], words[bad["key"]][1]
        if good["value"] < 75:
            return f"{start}. The biggest problem: {down}."
        if bad["value"] >= 75:
            return f"{start}: {up}."
        return f"{start}: {up}, but {down}."
