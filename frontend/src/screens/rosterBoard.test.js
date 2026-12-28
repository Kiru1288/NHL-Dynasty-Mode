import React from "react";
import { fireEvent, render, screen, within } from "@testing-library/react";
import { RosterScreen } from "./RosterScreen";

let mockState;
const mockSetScreen = jest.fn();
jest.mock("../game/GameUIContext", () => ({
  useGameUI: () => ({ franchiseState: mockState, setScreen: mockSetScreen, setRosterRowIndex: () => {} }),
}));
jest.mock("../services/api", () => ({ api: { get: () => Promise.resolve({ data: {} }) } }));
jest.mock("../services/franchiseService", () => ({
  peekStatsCentral: () => ({}),
  getStatsCentral: () => Promise.resolve({}),
  getProspectSigningInterest: () => Promise.resolve({ players: {} }),
  getRosterMoves: () => Promise.resolve({}),
  getPlayerGameLog: () => Promise.resolve({}),
  searchAllPlayers: () => Promise.resolve({ results: [] }),
}));

const NAMES = [
  ["Elias Pettersson", "C", 87, 89, 27, 11.6, 6, 51], ["Brock Boeser", "RW", 87, 84, 29, 7.25, 6, 48], ["Jonathan Lekkerimäki", "RW", 84, 90, 22, 0.92, 1, 3],
  ["Marco Rossi", "C", 83, 88, 24, 5, 2, 22], ["Conor Garland", "RW", 83, 83, 30, 6, 6, 50], ["Jake DeBrusk", "LW", 83, 83, 29, 5.5, 5, 48], ["Filip Chytil", "C", 81, 82, 26, 4.44, 1, 13],
  ["Nils Höglander", "LW", 80, 82, 25, 3, 2, 25], ["Drew O'Connor", "LW", 79, 79, 27, 2.5, 1, 21], ["Teddy Blueger", "C", 78, 78, 31, 1.8, 1, 26], ["Aatu Räty", "C", 77, 82, 23, 0.78, 1, 11],
  ["Linus Karlsson", "RW", 76, 77, 26, 0.78, 1, 8], ["Max Sasson", "C", 74, 76, 25, 0.78, 1, 6],
  ["Elias Pettersson", "D", 87, 89, 22, 0.91, 1, 10], ["Filip Hronek", "D", 85, 86, 28, 7.25, 6, 49], ["Zeev Buium", "D", 82, 92, 20, 0.97, 1, 12], ["Marcus Pettersson", "D", 82, 82, 30, 5.5, 5, 27],
  ["Tyler Myers", "D", 79, 79, 36, 3, 1, 21], ["Tom Willander", "D", 78, 87, 21, 0.95, 2, 14], ["Victor Mancini", "D", 75, 81, 24, 0.87, 1, 7], ["Pierre-Olivier Joseph", "D", 74, 75, 27, 0.78, 1, 9],
  ["Thatcher Demko", "G", 85, 85, 30, 8.5, 3, 0], ["Kevin Lankinen", "G", 83, 83, 31, 4.5, 4, 0],
];
function build(playing) {
  const nhl = NAMES.map(([name, position, ovr, pot, age, cap, term, pts], i) => {
    const goalie = position === "G";
    const line = goalie
      ? { gp: 40 - i % 9, wins: 22, losses: 14, otl: 4, sv_pct: 0.908, gaa: 2.71 }
      : { gp: 70 - (i % 5) * 4, g: Math.round(pts * 0.4), a: pts - Math.round(pts * 0.4), pts, plus_minus: (i % 7) - 3, shots: 90 + i, hits: 40 + i, toi: 19.4 - i * 0.4 };
    return {
      player_id: `p${i}`, name, position, ovr, effective_ovr: ovr, season_start_ovr: ovr - [2, 0, -1, 4][i % 4], potential: pot, potential_score: pot, dev_potential: pot, age, nationality: ["SWE", "USA", "CAN"][i % 3], shoots: i % 2 ? "R" : "L", catches: goalie ? "L" : undefined,
      team_id: "VAN", league: "NHL", counts_active: true, morale: [0.82, 0.6, 0.72, 0.3][i % 4], fatigue: (i * 7) % 60,
      contract: { cap_hit: cap, years_left: term, years: term, is_signed: true, type: "STANDARD", clause: i % 4 ? "None" : "NMC" },
      attr: goalie ? { gk: ovr, iq: 80, agg: 50, dur: 77, ht: 193, wt: 87 } : { phy: 60 + i, spd: 90 - i, skt: 88 - i, sht: 80, pas: 84, def: 70, iq: 82, ht: 185, wt: 88 },
      ...(playing ? { season_stats: line } : { career_seasons: [{ season: "2025-26", ...line }] }),
      injury_status: i === 6 ? "injured" : undefined, is_injured: i === 6, injury_games_remaining: i === 6 ? 9 : 0,
    };
  });
  const id = (n, pos) => nhl.find((p) => p.name === n && (!pos || p.position === pos)).player_id;
  const f = nhl.filter((p) => !["D", "G"].includes(p.position)); const d = nhl.filter((p) => p.position === "D"); const at = (rows, i) => rows[i]?.player_id || "";
  const other = nhl.slice(0, 20).map((p, i) => ({ ...p, player_id: `q${i}`, name: `Other ${p.name}`, team_id: "BOS" }));
  return {
    session_id: "s", season_label: "2026-27", stats_revision: 1, user_team_id: "VAN",
    team: { id: "VAN", name: "Vancouver Canucks", abbr: "VAN", cap_snapshot: { upper_limit_m: 104, total_cap_hit_m: 74.56, usable_cap_space_m: 29.44, nhl_spcs_used: 40 } },
    roster_browser: { organizations: [{ team_id: "VAN", abbr: "VAN", name: "Vancouver Canucks", nhl, ahl: nhl.slice(7, 12).map((p, i) => ({ ...p, player_id: `a${i}`, league: "AHL" })), echl: [], prospects: [] }, { team_id: "BOS", abbr: "BOS", name: "Boston Bruins", nhl: other, ahl: [], echl: [], prospects: [] }], development_leagues: [{ teams: [] }] },
    lines: { even_strength: { forwards: [0, 1, 2, 3].map((n) => ({ id: `F${n}`, name: `Line ${n + 1}`, slots: { LW: at(f, n * 3), C: at(f, n * 3 + 1), RW: at(f, n * 3 + 2) } })), defense: [0, 1, 2].map((n) => ({ id: `D${n}`, name: `Pair ${n + 1}`, slots: { LD: at(d, n * 2), RD: at(d, n * 2 + 1) } })), goalies: [{ slots: { Starter: id("Thatcher Demko"), Backup: id("Kevin Lankinen") } }] },
      powerplay: { forwards: [{ name: "PP1", slots: { LW: at(f, 0), C: at(f, 1), RW: at(f, 2) } }] } },
  };
}
const dump = (name) => {
  if (!process.env.ROSTER_DUMP) return;
  require("fs").writeFileSync(`${process.env.ROSTER_DUMP}/${name}.html`, document.body.innerHTML);
};
const tab = (name) => fireEvent.click(within(document.querySelector(".rs")).getAllByRole("button", { name })[0]);

test("skaters and goalies get their own headings, and jersey numbers are never invented", () => {
  mockState = build(false);
  render(<RosterScreen />);
  dump("overview");
  expect(screen.getByText("Save %", { selector: ".rs-head button" })).toBeInTheDocument();
  expect(document.querySelectorAll(".rs-row")).toHaveLength(23);
  expect(document.querySelector(".rs-list").textContent).not.toMatch(/#\d/);
  expect(screen.getAllByText(/stats: 2025-26/).length).toBe(3);
  // At his peak reads as words, not a potential below his overall.
  expect(within(screen.getByText("Brock Boeser").closest(".rs-row")).getByText("At peak")).toBeInTheDocument();
  expect(screen.getByText("23/23")).toBeInTheDocument();
  // Season growth sits beside the overall: + when he's up, − when he's down.
  expect(screen.getAllByRole("img", { name: "Up 2 overall this season" }).length).toBeGreaterThan(0);
  expect(screen.getAllByRole("img", { name: "Down 1 overall this season" }).length).toBeGreaterThan(0);
});

test("headings sort and reverse, and one click opens the player's file", () => {
  mockState = build(true);
  render(<RosterScreen />);
  const first = () => document.querySelector(".rs-row strong").textContent;
  tab("Age");
  expect(first()).toBe("Jonathan Lekkerimäki");
  tab(/^Age/);
  expect(first()).toBe("Teddy Blueger");
  fireEvent.click(document.querySelector(".rs-row"));
  expect(screen.getByRole("tab", { name: "Overview" })).toBeInTheDocument();
});

test("every view renders", () => {
  mockState = build(true);
  render(<RosterScreen />);
  ["Stats", "Contracts", "Growth", "Usage", "Health & mood", "Attributes", "Depth chart"].forEach((name) => {
    tab(name);
    dump(name.toLowerCase().replace(/\W+/g, "_"));
    expect(document.querySelectorAll(".rs-row, .rs-tile").length).toBeGreaterThan(18);
  });
  tab("Overview");
  tab("All NHL");
  dump("league");
  expect(document.querySelectorAll(".rs-row")).toHaveLength(43);
  tab(/^AHL/);
  expect(document.querySelectorAll(".rs-row")).toHaveLength(5);
  tab(/^ECHL/);
  dump("empty");
  expect(screen.getByText("No players here")).toBeInTheDocument();
  tab(/^NHL/);
  tab(/need attention/);
  dump("attention");
  expect(screen.getAllByText(/Unhappy/).length).toBeGreaterThan(0);
  tab(/Show everyone/);
  tab("Filters");
  dump("filters");
  fireEvent.change(screen.getByLabelText("Choose a club"), { target: { value: "BOS" } });
  expect(screen.queryByRole("button", { name: "Depth chart" })).toBeNull();
  expect(screen.queryByText("Contracts", { selector: "dt" })).toBeNull();
});
