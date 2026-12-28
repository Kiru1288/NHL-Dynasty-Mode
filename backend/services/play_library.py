"""Load plays.json and read player and puck positions at any moment.

    lib  = PlayLibrary("plays.json")
    play = lib.pick("breakout", forecheck="122")   # or neutral_zone, oz_trick, defense
    f    = lib.frame(play, 2.35)                   # seconds into the play
    f["puck"], f["home"]["LW"], f["away"]["D1"], f["carrier"]

Positions are (x, y) in feet on a 200 x 85 rink, home attacking right.
flip_ends=True makes the same team attack left; flip_sides=True swaps top and bottom.
"carrier" is a role name, or None while the puck is loose or in the air.
"""
import json
import random


class PlayLibrary:
    def __init__(self, path):
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        self.meta = data["meta"]
        self.plays = data["plays"]
        self.by_id = {p["id"]: p for p in self.plays}
        self.rate = self.meta["samples_per_second"]

    def find(self, category=None, group=None, forecheck=None):
        return [p for p in self.plays
                if (category is None or p["category"] == category)
                and (group is None or p["group"] == group)
                and (forecheck is None or p["forecheck"] == forecheck)]

    def pick(self, category=None, group=None, forecheck=None, rng=random):
        options = self.find(category, group, forecheck)
        return rng.choice(options) if options else None

    def duration(self, play):
        return (len(play["puck"]) - 1) / self.rate

    def frame(self, play, t, flip_ends=False, flip_sides=False):
        last = len(play["puck"]) - 1
        u = min(max(t * self.rate, 0), last)
        i = int(u)
        j, f = min(i + 1, last), u - i

        def at(track):
            x = track[i][0] + (track[j][0] - track[i][0]) * f
            y = track[i][1] + (track[j][1] - track[i][1]) * f
            return (200 - x if flip_ends else x, 85 - y if flip_sides else y)

        return {"puck": at(play["puck"]),
                "home": {k: at(v) for k, v in play["home"].items()},
                "away": {k: at(v) for k, v in play["away"].items()},
                "carrier": play["carrier"][i]}
