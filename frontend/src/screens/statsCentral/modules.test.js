import * as screen from "../StatsCentralScreen";
import * as table from "./table";
import * as format from "./format";
import * as config from "./config";

test("Stats Central loads through its split modules", () => {
  expect(typeof screen.StatsCentralScreen).toBe("function");
  expect(typeof table.DataTable).toBe("function");
  expect(typeof table.PagedDataTable).toBe("function");
  expect(Array.isArray(config.SC_LEAGUES)).toBe(true);
});

test("shared formatters keep missing values distinct from zero", () => {
  expect(format.fmtTwo(null)).toBe("—");
  expect(format.fmtTwo(0)).toBe("0.00");
  expect(format.fmtPct(undefined)).toBe("—");
});

test("cellValue preserves zero and replaces null/undefined/empty with em-dash", () => {
  expect(table.cellValue(0)).toBe(0);
  expect(table.cellValue(null)).toBe("—");
  expect(table.cellValue(undefined)).toBe("—");
  expect(table.cellValue("")).toBe("—");
});

test("statColumn configures alignment, sort toggle and default render", () => {
  const toggles = [];
  const sort = { toggle: (key, dir) => toggles.push([key, dir]) };
  const numCol = table.statColumn("PTS", "pts", { sort });
  const textCol = table.statColumn("Player", "name", { left: true, sort });

  expect(numCol.align).toBe("right");
  expect(textCol.align).toBeUndefined();
  expect(numCol.render({ pts: 0 })).toBe(0);
  expect(numCol.render({ pts: null })).toBe("—");

  numCol.onClick();
  textCol.onClick();
  expect(toggles).toEqual([
    ["pts", "desc"],
    ["name", "asc"],
  ]);
});

test("rankMapFor ranks eligible rows competitively and skips unranked metrics", () => {
  const rows = [
    { player_id: "a", gp: 10, pts: 12 },
    { player_id: "b", gp: 10, pts: 12 },
    { player_id: "c", gp: 10, pts: 9 },
    { player_id: "d", gp: 0, pts: 0 },
  ];
  const ranks = table.rankMapFor(rows, { key: "pts", dir: "desc" });
  expect(ranks.get("a")).toBe(1);
  expect(ranks.get("b")).toBe(1);
  expect(ranks.get("c")).toBe(3);
  expect(ranks.has("d")).toBe(false);

  expect(table.rankMapFor(rows, { key: "gp", dir: "desc" })).toBeNull();
  expect(table.rankMapFor(rows, { key: "name", dir: "asc" })).toBeNull();
});

test("normalizeStatsMenu maps legacy menu ids to the current 5-tab navigation", () => {
  expect(config.normalizeStatsMenu("team")).toBe("team_stats");
  expect(config.normalizeStatsMenu("players")).toBe("player_stats");
  expect(config.normalizeStatsMenu("awards")).toBe("league_leaders");
  expect(config.normalizeStatsMenu("playoff")).toBe("playoffs");
  expect(config.normalizeStatsMenu("unknown")).toBe("team_stats");
});
