import React from "react";
import { fireEvent, render, screen, within } from "@testing-library/react";
import { PlayerProfileModal } from "./RosterScreen";
import { api } from "../services/api";
import { getPlayerGameLog } from "../services/franchiseService";

jest.mock("../services/api", () => ({ api: { get: jest.fn() } }));
jest.mock("../services/franchiseService", () => ({ getPlayerGameLog: jest.fn() }));
jest.mock("../components/PlayerHeadshot", () => () => null);

const franchiseState = { season_label: "2026-27", session_id: "test", stats_revision: 1 };

beforeEach(() => {
  jest.clearAllMocks();
  getPlayerGameLog.mockResolvedValue({});
});

test("the Stats tab shows a promoted skater's results for each AHL affiliate", async () => {
  const ahlSeasons = [
    { season: "2026-27", league: "AHL", team: "San Jose Barracuda", gp: 15, g: 4, a: 9, pts: 13 },
    { season: "2026-27", league: "AHL", team: "San Diego Gulls", gp: 8, g: 3, a: 2, pts: 5 },
  ];
  api.get.mockResolvedValue({ data: { found: true, ahl_seasons: ahlSeasons } });
  const player = {
    id: "prospect-1",
    name: "Call-up",
    position: "C",
    league: "NHL",
    teamName: "Anaheim Ducks",
    season_stats: { league: "NHL", gp: 3, pts: 1 },
    minor_season: { league: "AHL", team: "Projection", gp: 40 },
  };
  render(<PlayerProfileModal player={player} franchiseState={franchiseState} />);
  fireEvent.click(screen.getByRole("tab", { name: "Stats" }));

  const table = await screen.findByRole("table", { name: "AHL stats" });
  const barracuda = within(table).getByRole("row", { name: /San Jose Barracuda AHL 15 4 9 13/ });
  const gulls = within(table).getByRole("row", { name: /San Diego Gulls AHL 8 3 2 5/ });
  expect(within(barracuda).getByText("AHL")).toHaveClass("pdx-chip");
  expect(within(gulls).getByText("AHL")).toHaveClass("pdx-chip");
  expect(screen.getByText("3 GP · 1 PTS")).toBeInTheDocument();
  expect(screen.queryByText(/Projection/)).toBeNull();

  fireEvent.click(screen.getByRole("tab", { name: "Career" }));
  await screen.findByText("No trophies in this save yet.");
  const career = screen.getByRole("table", { name: "Season by season" });
  expect(within(career).getByRole("row", { name: /San Jose Barracuda AHL 15/ })).toBeInTheDocument();
  expect(within(career).getByRole("row", { name: /San Diego Gulls AHL 8/ })).toBeInTheDocument();
});

test("the Stats tab shows a goalie's AHL record and shutouts", async () => {
  api.get.mockResolvedValue({ data: { found: true, ahl_seasons: [
    { season: "2025-26", league: "AHL", team: "Coachella Valley Firebirds", gp: 10, wins: 7,
      losses: 2, otl: 1, sv_pct: 0.923, gaa: 2.11, shutouts: 2 },
  ] } });
  render(<PlayerProfileModal player={{ id: "g1", name: "Goalie", position: "G" }} franchiseState={franchiseState} />);
  fireEvent.click(screen.getByRole("tab", { name: "Stats" }));

  const table = await screen.findByRole("table", { name: "AHL stats" });
  expect(within(table).getByRole("columnheader", { name: "SO" })).toBeInTheDocument();
  expect(within(table).getByRole("row", {
    name: /Coachella Valley Firebirds AHL 10 7 2 1 .*923 2\.11 2/,
  })).toBeInTheDocument();
});
