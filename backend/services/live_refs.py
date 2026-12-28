"""How the officials work a game.

What real referees do, and what is copied here:
  * Two referees share the ice. One is deep near the goal line, one trails the play. An infraction has to be SEEN: distance and
    bodies in the way decide that.
  * Every referee has his own standard. Some call everything, some let them play, and each keeps his own line through a game.
  * They manage the game. The whistle gets quieter late in a close game and in overtime, and a side that has just had two in a
    row is less likely to get a third.
  * An obvious one (a man hauled down with the puck, a stick in the face) is nearly always called. A tug on the hands away from
    the puck is often let go.
  * The arm goes up at once, but the whistle waits until the guilty side touches the puck.

The engine alone decides which penalties are on the game sheet. This module only decides about everything else: which other
infractions happen, why they are not called, and how loudly the bench takes it."""
from __future__ import annotations

import random
import zlib
from typing import Any, Dict, Optional

NAMES = ("Bouchard", "Halloran", "Prpic", "Lindqvist", "McCaig", "Tremblay", "Osterman", "Vasko", "Dunleavy", "Reinholt", "Sauve", "Kerrigan", "Moberg", "Fortin", "Haskell", "Wozniak")
STYLES = (("strict", 0.72, "Calls it tight"), ("even", 0.95, "By the book"), ("loose", 1.30, "Lets them play"))
# how often something against the rules happens in each kind of moment, and how plain it is to see (0 to 1)
ACTS = {
    "poke": (("tripping", 0.75, 3.0), ("slashing", 0.45, 2.0), ("hooking", 0.40, 2.0)),
    "chase": (("hooking", 0.50, 3.0), ("holding", 0.45, 2.0), ("tripping", 0.75, 1.0)),
    "wall": (("holding", 0.35, 3.0), ("cross_checking", 0.55, 2.0), ("roughing", 0.60, 1.0)),
    "hit": (("boarding", 0.80, 1.0), ("interference", 0.55, 2.0), ("roughing", 0.60, 1.0)),
    "crease": (("cross_checking", 0.50, 3.0), ("holding", 0.35, 2.0), ("slashing", 0.45, 1.0)),
}
RATE = {"poke": 0.012, "chase": 0.030, "wall": 0.028, "hit": 0.035, "crease": 0.008}
LABEL = {"tripping": "TRIP", "hooking": "HOOK", "holding": "HOLD", "slashing": "SLASH", "high_sticking": "HIGH STICK", "cross_checking": "CROSS-CHECK", "roughing": "ROUGHING",
         "interference": "INTERFERENCE", "boarding": "BOARDING", "delay": "DELAY OF GAME", "too_many_men": "TOO MANY MEN", "fighting": "FIGHT"}
WHY = {"unseen": "The ref was looking the other way", "blocked": "Bodies in his way", "let_go": "The ref lets that go", "swallowed": "Whistle stays in the pocket late",
       "evened": "They have had the last two"}
CAP, GAP = 4, 320.0            # most in one game, and the fewest seconds between two


class Crew:
    def __init__(self, seed: Any) -> None:
        r = random.Random(zlib.crc32(f"{seed}|crew".encode()))
        self.names = r.sample(NAMES, 2)
        self.style, self.slack, self.word = r.choices(STYLES, weights=(0.28, 0.44, 0.28), k=1)[0]
        self.rng = random.Random(zlib.crc32(f"{seed}|calls".encode()))
        self.last, self.n = -999.0, 0
        self.log: Dict[str, int] = {"home": 0, "away": 0}      # infractions against each side that were let go
        self.calls: list = []                                  # sides of the penalties called, in order

    def view(self) -> Dict[str, Any]:
        return {"names": list(self.names), "style": self.word, "missed": dict(self.log)}

    def happens(self, kind: str, gc: float, busy: bool) -> Optional[str]:
        """Does this moment go over the line? The name of the infraction, or None. Never while a real penalty is on its way."""
        if busy or self.n >= CAP or gc - self.last < GAP:
            return None
        if self.rng.random() > RATE[kind] * self.slack:
            return None
        acts = ACTS[kind]
        return self.rng.choices([a[0] for a in acts], weights=[a[2] for a in acts], k=1)[0]

    def ruling(self, kind: str, act: str, side: str, gc: float, diff: int, far: float, screened: int) -> str:
        """Why this one is not called. ``far`` is feet to the nearer referee, ``screened`` how many men stand in his way."""
        plain = next((a[1] for a in ACTS[kind] if a[0] == act), 0.5)
        w = {"unseen": 0.4 + max(0.0, far - 35.0) / 25.0, "blocked": 0.9 * screened, "let_go": (1.4 - plain) * self.slack,
             "swallowed": 2.5 if (gc > 3000.0 and abs(diff) <= 1) or gc >= 3600.0 else 0.0,
             "evened": 1.6 if self.calls[-2:] == [side, side] else 0.0}
        self.last, self.n = gc, self.n + 1
        self.log[side] = self.log.get(side, 0) + 1
        return self.rng.choices(list(w), weights=list(w.values()), k=1)[0]
