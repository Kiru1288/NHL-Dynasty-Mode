import {
  competitionRanks,
  rankLabel,
  stableSort,
  leaderboardRows,
  metricDirection,
  fmtSavePct,
  fmtPointsPct,
  fmtPercent,
  fmtToi,
  fmtOvr,
  rate,
  per60,
  seasonHasStarted,
  categoryLeader,
  UNAVAILABLE,
} from "./statsCore";

const rows = [
  { id: "a", name: "Able", pts: 10, gp: 8 },
  { id: "b", name: "Baker", pts: 12, gp: 8 },
  { id: "c", name: "Cole", pts: 10, gp: 6 },
  { id: "d", name: "Dunn", pts: 7, gp: 8 },
  { id: "e", name: "Eck", pts: null, gp: 0 },
];

test("tied values share a competition rank and the next rank skips", () => {
  const ranks = competitionRanks(rows, (r) => r.pts);
  expect(ranks.get("b")).toBe(1);
  expect(ranks.get("a")).toBe(2);
  expect(ranks.get("c")).toBe(2);
  expect(ranks.get("d")).toBe(4);
  expect(ranks.has("e")).toBe(false);
  expect(rankLabel(2, ranks)).toBe("T-2");
  expect(rankLabel(1, ranks)).toBe("1");
});

test("ascending metrics rank the lowest value first", () => {
  expect(metricDirection("gaa")).toBe("asc");
  expect(metricDirection("ga")).toBe("asc");
  expect(metricDirection("pts")).toBe("desc");
  const ranks = competitionRanks([{ id: "x", gaa: 2.1 }, { id: "y", gaa: 3.4 }], (r) => r.gaa, { direction: "asc" });
  expect(ranks.get("x")).toBe(1);
});

test("stable sort keeps original order for full ties and sinks missing values", () => {
  const sorted = stableSort(
    [{ id: 1, v: 5 }, { id: 2, v: null }, { id: 3, v: 5 }, { id: 4, v: 9 }],
    (r) => r.v
  );
  expect(sorted.map((r) => r.id)).toEqual([4, 1, 3, 2]);
});

test("leaderboard breaks ties by fewer games, then name, without inventing a sole leader", () => {
  const board = leaderboardRows(rows, "pts");
  expect(board.map((r) => r.id)).toEqual(["b", "c", "a", "d"]);
  expect(board[1]._rankLabel).toBe("T-2");
  expect(board[2]._rankLabel).toBe("T-2");
});

test("filtered population ranks only within that population", () => {
  const ottawa = rows.filter((r) => r.id === "d");
  const league = competitionRanks(rows, (r) => r.pts);
  const local = competitionRanks(ottawa, (r) => r.pts);
  expect(league.get("d")).toBe(4);
  expect(local.get("d")).toBe(1);
});

test("goalie leaderboards apply a games-played gate", () => {
  const goalies = [
    { id: "g1", sv_pct: 0.95, gp: 1 },
    { id: "g2", sv_pct: 0.92, gp: 10 },
  ];
  const board = leaderboardRows(goalies, "sv_pct");
  expect(board.map((r) => r.id)).toEqual(["g2"]);
});

test("zero denominators are unavailable, not zero", () => {
  expect(rate(3, 0)).toBeNull();
  expect(per60(3, 0)).toBeNull();
  expect(rate(0, 10)).toBe(0);
});

test("formatting is consistent", () => {
  expect(fmtSavePct(0.9127)).toBe(".913");
  expect(fmtSavePct(91.27)).toBe(".913");
  expect(fmtSavePct(null)).toBe(UNAVAILABLE);
  expect(fmtPointsPct(0.625)).toBe(".625");
  expect(fmtPercent(0.25)).toBe("25.0%");
  expect(fmtPercent(25)).toBe("25.0%");
  expect(fmtToi(17.5)).toBe("17:30");
  expect(fmtToi(0)).toBe(UNAVAILABLE);
  expect(fmtOvr(86.6)).toBe("87");
  expect(fmtOvr(undefined)).toBe(UNAVAILABLE);
});

test("category leader reports every player sharing the lead", () => {
  const lead = categoryLeader(
    [{ id: "a", g: 4, gp: 5 }, { id: "b", g: 4, gp: 5 }, { id: "c", g: 2, gp: 5 }],
    (r) => r.g
  );
  expect(lead.value).toBe(4);
  expect(lead.players.map((p) => p.id)).toEqual(["a", "b"]);
});

test("no leader before anyone has played or scored", () => {
  expect(categoryLeader([{ id: "a", g: 0, gp: 0 }, { id: "b", g: 0, gp: 0 }], (r) => r.g)).toBeNull();
  expect(categoryLeader([{ id: "a", g: 0, gp: 3 }], (r) => r.g)).toBeNull();
});

test("rate leaders respect the games-played gate", () => {
  const lead = categoryLeader(
    [{ id: "hot", pts: 3, gp: 1 }, { id: "steady", pts: 8, gp: 6 }],
    (r) => r.pts / r.gp,
    { minGp: 5 }
  );
  expect(lead.players.map((p) => p.id)).toEqual(["steady"]);
});

test("negative values can lead when allowed (GSAx)", () => {
  const lead = categoryLeader([{ id: "g", gsax: -1.2, gp: 3 }], (r) => r.gsax, { allowNonPositive: true });
  expect(lead.value).toBe(-1.2);
});

test("season has not started until a club has played", () => {
  expect(seasonHasStarted([{ gp: 0 }, { games_played: 0 }])).toBe(false);
  expect(seasonHasStarted([{ gp: 0 }, { gp: 1 }])).toBe(true);
});
