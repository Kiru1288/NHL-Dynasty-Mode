import { ago, byFranchise } from "./MainMenu";

test("saves of one franchise share a card, newest first", () => {
  const g = byFranchise([{ slot: "b", franchise: "x" }, { slot: "old" }, { slot: "a", franchise: "x" }]);
  expect(g.map((x) => x.saves.map((s) => s.slot))).toEqual([["b", "a"], ["old"]]);
});

test("save age reads in plain words", () => {
  const now = 1_800_000_000_000;
  const at = (min) => ago(now / 1000 - min * 60, now);
  expect([at(0), at(5), at(180), at(1440), at(4320)]).toEqual(["just now", "5 min ago", "3 h ago", "yesterday", "3 days ago"]);
});
