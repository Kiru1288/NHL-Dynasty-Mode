import React from "react";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import QuickSim from "./QuickSim";
import { readGoals, scorerBoard } from "./quickSimGoals";
import { liveAdvance, liveCommit, liveEvents, liveResume } from "../services/franchiseService";

jest.mock("../components/PlayerHeadshot", () => () => null);
jest.mock("../utils/teamLogos", () => ({ getTeamLogoSrc: () => "" }));
jest.mock("../services/franchiseService", () => ({
  liveAdvance: jest.fn(), liveCommit: jest.fn(), liveEvents: jest.fn(), liveResume: jest.fn(),
}));

const initial = { session_id: "season", seq: 2, status: "paused", clock: { period: 1, sec_elapsed_game: 300 },
  teams: { away: { abbr: "OTT" }, home: { abbr: "UTA" } } };
const goal = { seq: 1, type: "goal", clock: "16:00", period: 1, description: "Ottawa scores",
  shooter_name: "Smith", goalie_name: "Jones", shot_loc: { x: -70, y: 12 }, side: "away" };
const hit = { seq: 2, type: "hit", period: 1, description: "Big hit" };

beforeEach(() => {
  jest.clearAllMocks();
  liveEvents.mockResolvedValue({ events: [goal, hit], last_seq: 2, snapshot_lite: initial });
});

test("resumed plays stay paused and share selection and filters with the rink", async () => {
  const watch = jest.fn();
  render(<QuickSim initial={initial} onWatch={watch}/>);
  await screen.findByRole("button", { name: /Big hit/ });
  fireEvent.click(screen.getByText("Shot map"));
  fireEvent.click(screen.getByLabelText("16:00 Ottawa scores"));
  fireEvent.click(screen.getByText("Play by play"));
  expect(screen.getByRole("button", { name: /Smith on Jones/ }).getAttribute("aria-pressed")).toBe("true");
  fireEvent.change(screen.getByLabelText("Play type"), { target: { value: "Goals" } });
  expect(screen.queryByText("Big hit")).toBeNull();
  fireEvent.change(screen.getByLabelText("Period"), { target: { value: "2" } });
  fireEvent.click(screen.getByText("Shot map"));
  expect(screen.queryByLabelText("16:00 Ottawa scores")).toBeNull();
  fireEvent.click(screen.getByText("Watch on ice"));
  expect(watch).toHaveBeenCalledTimes(1);
  expect(liveAdvance).not.toHaveBeenCalled();
});

test("each goal says what it meant", () => {
  const g = (seq, side, away, home, name, more = {}) => ({ seq, type: "goal", side, shooter_name: name, period: 1, score_after: { away, home }, ...more });
  const goals = readGoals([
    g(1, "away", 1, 0, "Smith"), g(2, "home", 1, 1, "Lee"), g(3, "away", 2, 1, "Smith", { strength: "PP" }), g(4, "away", 3, 1, "Smith", { empty_net: true }),
  ], initial.teams, true);
  expect(goals.map(x => x.meaning)).toEqual(["OTT open the scoring", "UTA tie it 1-1", "OTT take a 2-1 lead", "OTT go up by 2"]);
  expect(goals[2].tags).toEqual(["Game winner", "Power play"]);
  expect(goals[3].night).toBe(3);
});

test("period skip stops at the horn and final saves once on confirmation", async () => {
  const saved = jest.fn();
  liveAdvance.mockResolvedValueOnce({ events: [], last_seq: 2, snapshot_lite: {
    status: "intermission", clock: { intermission: true, period: 1, sec_elapsed_game: 1200 },
  }}).mockResolvedValueOnce({ events: [], last_seq: 3, snapshot_lite: { status: "final", final: { decision: "OT" } } });
  render(<QuickSim initial={initial} onSaved={saved}/>);
  await screen.findByRole("button", { name: /Big hit/ });
  fireEvent.click(screen.getByText("Sim period"));
  await screen.findByText("Next period");
  expect(liveResume).toHaveBeenCalledWith("season");
  expect(liveAdvance).toHaveBeenCalledWith("season", { quick_sim: true, since_seq: 2, until_t: 308, sim_to_end: false, sim_period: true });
  fireEvent.click(screen.getByText("Sim to end"));
  await screen.findByText("Final / OT");
  expect(liveCommit).not.toHaveBeenCalled();
  fireEvent.click(screen.getByText("Save result & return"));
  await waitFor(() => expect(saved).toHaveBeenCalledTimes(1));
  expect(liveCommit).toHaveBeenCalledTimes(1);
});

test("new games play automatically at the selected speed and recover from an interrupted update", async () => {
  const fresh = { ...initial, status: "pregame", seq: 0, clock: { period: 1, sec_elapsed_game: 0 } };
  liveEvents.mockResolvedValueOnce({ events: [], last_seq: 0, snapshot_lite: fresh });
  liveAdvance.mockRejectedValueOnce(new Error("offline"));
  render(<QuickSim initial={fresh} />);
  fireEvent.click(await screen.findByRole("button", { name: "Speed 8×" }));
  await screen.findByRole("alert", {}, { timeout: 3000 });
  expect(liveAdvance).toHaveBeenCalledWith("season", { quick_sim: true, since_seq: 0, until_t: 16, sim_to_end: false, sim_period: false });
  fireEvent.click(screen.getByText("Reload game"));
  await screen.findByRole("button", { name: /Big hit/ });
  expect(liveAdvance).toHaveBeenCalledTimes(1);
});

test("the scorer board counts tonight and the season without counting a goal twice", () => {
  const roster = { a: { name: "Ace", side: "home", pos: "C", number: 9, season_goals: 11 }, b: { name: "Bo", side: "home", pos: "D", season_goals: 14 },
    g: { name: "Net", side: "home", pos: "G" }, x: { name: "Other", side: "away", pos: "C", season_goals: 30 } };
  const rows = scorerBoard([{ seq: 3, side: "home", shooter_id: "a" }, { seq: 9, side: "home", shooter_id: "a" }], roster, "home", 5);
  expect(rows.map(r => [r.name, r.tonight, r.season])).toEqual([["Ace", 2, 12], ["Bo", 0, 14]]);
});
